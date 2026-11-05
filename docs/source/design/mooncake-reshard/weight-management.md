# Weight Management Architecture

Mooncake Store manages one immutable model-weight revision as a first-class
resource. A caller discovers the revision by its exact identity, acquires a
revision lease, resolves its immutable manifest, and then transfers the
manifest's payload ranges. Callers do not need to know the manifest object key
in advance.

This design adds revision-level discovery and lifecycle control without adding
independent tensor-level management metadata.

The C++ client and the Python [managed revision API](../../api-reference/python/mooncake-store.md#managed-model-weight-revisions)
use the same Master RPCs. The Python writer also handles placement planning,
manifest publication and payload transfers.

## Authority Model

Three records have distinct authority:

| Authority | Location | Owns | Does not own |
| --- | --- | --- | --- |
| Weight Metadata Store | Store Master memory, HA OpLog, and standby-generated batch OpLog snapshot | exact revision discovery, availability, residency summary, operation progress, revision leases, manifest reference, lineage claims and generation watermarks | tensor geometry, payload contents, physical replica addresses, serving active head |
| `StoredWeightManifest` | immutable Store `METADATA` object | tensor descriptors and tensor-fragment-to-object-range mapping | lifecycle state, leases, live runtime addresses |
| Store object metadata | existing per-key Master metadata | replica placement and status in memory, local disk, DFS, or NoF | revision discovery, tensor meaning, serving activation |

```mermaid
flowchart TD
    C[Weight Metadata Store record] -->|manifest key and SHA-256| M[StoredWeightManifest]
    C -->|payload group ID| G[Store group]
    M -->|fragments: object key, offset, bytes| P[Weight payload objects]
    G --> M
    G --> P
    P --> O[Per-object replica metadata]
    M --> O
```

The metadata record stays outside the payload group. It therefore remains
discoverable while the group is cold, degraded, deleting, or physically
absent. The manifest and every payload object share one `payload_group_id`.
Generic eviction and removal paths recognize that group as managed and cannot
independently reclaim one member.

`RemoveAll` removes eligible object metadata without issuing a whole-client
SSD wipe: a disk client may also hold managed weights or objects imported
concurrently. As with single-key removal, physical disk space is reclaimed by
the existing disk eviction path when eligible; successful metadata removal
does not promise immediate physical erasure.

Disk reclamation depends on the backend's eviction configuration and pressure
thresholds. With watermark eviction enabled, the client heartbeat selects
eligible disk records and asks the Master to release their replica metadata
before reclaiming storage. A record already removed by the Master is eligible;
a live managed-weight record is not. A physical bucket containing a live
protected record cannot be reclaimed as a whole. Disk occupancy below the
threshold may therefore remain after `RemoveAll`, and metadata accounting is
not a measurement of physical free disk space.

For independent files, a managed-weight rejection does not authorize deleting
that file or prevent reclaiming unrelated files in the same batch. Protected
files rotate behind other candidates so subsequent heartbeat passes can make
progress. Communication failures retain the pending files for retry.

New clients do not poll the legacy whole-client `PollRemoveAll` mailbox. Its
RPC remains for older clients, but the Master no longer produces wipe requests:
such a request cannot safely distinguish tenants, protected weights, or objects
written after the request was issued.

The group is a logical lifecycle boundary, not a distributed transaction.
Physical work may be partial while an operation is running. The metadata store keeps
the operation non-terminal until reconciliation observes the required state
for every member, or an explicit delete cancels the operation.

Replacement state is keyed by the lineage
`(tenant_id, namespace, resource_id, revision)`. Its claim and committed
generation watermark provide ordering, CAS fencing, and recovery. They do not
identify which generation a serving system has activated.

## Master Components

After tenant binding, Master RPC handlers forward requests to
`WeightStoreManager`. It owns revision metadata and lineage and group locks.
`MasterService` schedules reconciliation. `MasterStoreBackend` provides access
to object metadata, replica operations and the durable OpLog. Upserts acquire
the lineage lock before the group lock.

## Revision Identity and Manifest Location

A revision is addressed by:

```text
(tenant_id, namespace, resource_id, revision, weight_generation)
```

When multi-tenancy is disabled, the Master accepts only the `default` tenant
for weight imports. It rejects another tenant rather than silently changing
the revision identity while writing its OpLog entry. With multi-tenancy
enabled, the identity retains its tenant throughout publication and replay.

The first four fields form the lineage. Generations within a lineage increase
strictly. A replacement target must be newer than both its base generation and
the lineage's committed watermark.

Its manifest object key is canonical:

```text
weights/<namespace>/<resource_id>/<revision>/<weight_generation>/manifest
```

`WeightMetadataStore` validates that the payload group ID and manifest key are
the canonical values derived from the revision identity. The Master integration
separately validates those references against physical Store object type,
membership, count, logical bytes, and payload-key digest.

The three textual path components are UTF-8 URL-encoded as individual path
segments. The manifest is hard-pinned during import and stored as
`ObjectDataType::METADATA`. Payload fragments are stored as
`ObjectDataType::WEIGHT` in the same group.

After publication, the manifest key, manifest SHA-256, payload group ID,
payload-key SHA-256, payload count, and logical byte count are immutable.
The Master validates object type, exact group membership, count, logical
bytes, the digest of sorted payload keys, and the digest of the actual
payload-to-affinity mapping. The mapping digest is SHA-256 over the prefix
`weight-affinity-mapping-v1\n`, followed by records sorted by UTF-8 key bytes.
Each record encodes key, decimal object size, and affinity ID as
`<UTF-8-byte-length>:<value>\n`. Duplicate keys and empty mapping fields are
rejected. It deliberately does not parse
the tensor manifest body. A consumer must verify the stored manifest's identity
and SHA-256 before planning tensor ranges.

## State Model

Availability, physical residency, and an in-progress operation are separate:

| Dimension | Values | Meaning |
| --- | --- | --- |
| Availability | `IMPORTING`, `READY`, `DEGRADED`, `DELETING`, `DELETED` | whether the complete revision is safe to discover and load |
| Residency | `UNKNOWN`, `HOT`, `COLD`, `MIXED`, `ABSENT` | observed placement across required group members |
| Operation | `NONE`, `MIGRATING`, `REPAIRING` | durable non-terminal group work |

The current operation entry point starts `MIGRATING` toward HOT, COLD, or MIXED.
`REPAIRING` is reserved for a follow-up recovery workflow.

`READY` means the manifest and every required payload object have a readable
replica. DRAM eviction changes residency but does not by itself make a revision
unavailable. Missing required members produce `DEGRADED`; complete physical
removal produces the retained `DELETED`/`ABSENT` tombstone.

`HOT` requires every required payload to have a readable memory replica.
An incomplete revision with partial memory coverage reports `DEGRADED/MIXED`;
its hot ratio still uses the full declared logical size as the denominator.

Each background pass shares member and byte budgets across revisions and upsert
cleanup. Manifest promotion is a separate control item. The byte limit permits
one oversized first member to make progress. Lineage and revision sweeps
alternate priority; a separate lineage cursor prevents blocked retirement from
monopolizing later lineages. Cursors remain local scheduling hints.

Commit, abort, lease acquisition, operation start, and deletion check the
caller's `expected_metadata_generation`. Lease renewal and release use the
lease identity; reconciliation prepares mutations against the generation it
observes. A stale generation fails with `STALE_GENERATION`. An import commit can
be retried with the same generation and immutable manifest reference.

A lineage has at most one non-terminal replacement claim. The claim records a
`request_id`, base and target identities, mode, and phase. Retrying the same ID
with identical arguments resumes that claim; another request cannot create a
concurrent successor.

A revision's `WeightStoragePolicy` specifies the preferred residency, the hot
byte fraction for MIXED placement and the migration mode. A policy supplied
to `weight_put` or `weight_upsert` takes precedence over the `WeightStore`
instance default. If both are omitted, the Master supplies the policy.

- `MANUAL` requires explicit migration requests after import. Constructing
  `WeightStoragePolicy()` in Python selects MIXED, a 0.5 hot ratio and MANUAL.
- `PINNED` fixes placement at the preferred target.
- `AUTO` requires a Master with automatic migration support. Masters without
  that capability default to MIXED, a 0.5 hot ratio and MANUAL and reject
  explicit AUTO requests. Masters with the scheduler can use a configured
  default and migrate eligible revisions on memory pressure or access.

## Import and Publication

The managed upload sequence is:

1. `BeginWeightImport` creates or returns the `IMPORTING` metadata record and
   Store-issued canonical payload group ID.
2. The caller writes every payload object into that group.
3. The immutable `StoredWeightManifest` is committed last into the same group.
4. `CommitWeightImport` validates exact group membership and the manifest
   reference, then durably publishes `READY`.
5. `GetWeightRevision` or bounded `ListWeightRevisions` can discover it.

COLD and MIXED imports declare the physical payload layout before writing.
The Master places all payloads with the same affinity ID together. A MIXED
plan keeps each affinity intact, so the observed hot-byte fraction can differ
from the requested one. The declared layout is retained until commit so the
Master can reconstruct the plan after failover.

HOT payloads use ordinary memory segments. COLD payloads stream to the SSD
owner without first occupying a HOT segment. The SSD owner must enable local
offload. The manifest stays in memory for every placement. At commit the
Master validates the physical mapping digest, discards the temporary layout,
and publishes the observed placement as READY/HOT, READY/COLD or READY/MIXED.

Updating a policy to PINNED atomically records initial convergence when the
new placement is not already satisfied. A MIXED update always confirms the
affinity plan rather than comparing the observed ratio with the requested
ratio exactly. A single-affinity revision cannot select MIXED.

`READY` is never inferred from key prefixes. An abandoned import is handled by
the explicit abort/reconciliation policy. `weight_import_idle_timeout_ms`
(default `300000`, must be positive) bounds inactivity since the last accepted
member `PutStart`/`UpsertStart` or write-progressing `PutEnd`/`UpsertEnd`.
Failed requests, repeated Begin, and already-completed End retries do not extend
the window. Activity remains local to the leader; recovery grants importing
revisions a fresh full window. The timeout claim excludes admitted End calls and
rejects new End calls once abandonment starts. Data-plane transfers between
master requests are not observable activity: set this timeout above the longest
expected interval between those requests, including a large single-object upload.

## Load and Revision Leases

A reader first resolves the exact metadata identity with `GetWeightRevision`
and acquires a revision lease against the returned metadata generation. It then
reads and validates the manifest, plans ranges, and executes Store-to-runtime
transfers. The caller renews short leases until all transfer work reaches a
terminal state and releases the lease on both success and failure.

Renewal never shortens an existing lease: the new expiry is the later of the
current expiry and the renewal time plus the requested TTL. An expired lease
cannot be renewed.

A live revision lease blocks deletion and residency operations that could
remove the last readable replica. Revision leases do not replace framework
allocation guards, runtime binding generations, or Store's per-object read
leases; those protect different ownership boundaries.

## Generation Replacement

`WeightStore.weight_upsert(snapshot, adapter, *, replacing,
expected_metadata_generation, mode=WeightUpsertMode.PUT_FIRST,
tenant_id="default", policy=None, request_id=None)` creates a writer for a
higher generation in the same lineage as `replacing`. When `request_id` is
omitted, `WeightStore` deterministically hashes the canonical base identity,
target identity, mode, and `expected_metadata_generation`. The same call after
a lost begin response therefore derives the same ID. An explicit `request_id`
is used unchanged. This operation replaces one immutable generation with
another. A caller retrying an interrupted writer must supply the same
placement and immutable tensor contents and resubmit the selected fragments.
The writer derives the payload and transaction keys from the request and
placement. It does not compare tensor bytes on retry.

`PUT_FIRST` is the default. Store imports the target and publishes it `READY`
before durably fencing and retiring the base. New base leases and renewals are
then rejected, existing leases drain, and reconciliation deletes the base. A
failed target upload leaves the base intact. Peak storage approaches
two complete revisions.

`DELETE_FIRST` requires the base to have no active lease or lifecycle
operation. Store fences and deletes the base before allowing target payload
import. This reduces peak storage, but creates an unavailable interval until
the target reaches `READY`; a target failure cannot be rolled back to the
deleted base. HA recovery resumes either mode from the persisted claim phase
and observed revision/group state. If the DELETE_FIRST target import was
aborted after the base was deleted, retry the original request to restart
the target import.

## Residency, Migration, and Deletion

`StartWeightResidencyOperation` durably records the operation ID, target,
fenced metadata generation, and progress. Reconciliation then uses existing
per-object primitives:

- `MIGRATING` to `COLD` or `MIXED` removes memory replicas only after a readable
  cold replica exists for each affected member;
- `MIGRATING` to `HOT` queues promotion for every group member and waits until
  all required members have readable memory replicas;
- busy or incomplete members keep the operation in progress;
- loss of required members marks the revision `DEGRADED` while preserving its
  active operation; progress counters retain their high-water marks, while
  completion still requires all members to satisfy the target residency;
- an explicit delete returns `BUSY` while a live revision lease exists.
  Once accepted, deletion blocks new leases, removes the payloads, removes
  the manifest last, verifies absence and retains a tombstone.

Explicit migration currently uses the source segment owner's configured SSD.
Selecting a different SSD owner for an existing HOT replica is not part of
this stage. Direct COLD imports can select another disk owner and transfer
through the network path described above.

Migration can queue payload offloads before evicting memory replicas. If
offload capacity is unavailable, the operation remains pending. An explicit
delete can cancel a pending migration. Once generation and lease checks pass,
the Master publishes cancellation and `DELETING` together before removing
objects. Querying the cancelled operation returns its original target and
progress with the message `cancelled`.

Generic `BatchEvict`, quota eviction, explicit remove, and cleanup paths skip
managed groups. Only the weight lifecycle path may change their aggregate
residency or availability.

Reconciliation runs on a dedicated Master worker, not the general task-cleanup
thread, and is not exposed as a client RPC. A background pass shares a bounded
number of payload migration or member deletion actions across revisions. A
per-member cursor lets a large affinity span multiple passes. Its memory
replicas are released only after every cold replica in that affinity is ready.
This bounds physical action attempts,
not the time required for a durable write or the cost of observing group metadata.
Clients use operation and revision queries to observe convergence. The operation
`cursor` reports progress; it is not a client-controlled resume token.

## Recovery and HA Rollout

The Master publishes weight metadata, leases, operation records, lineage
claims and generation watermarks after their OpLog entries become durable.
Standby replay stores them in a separate namespace. The weight-state artifact
uses schema 5. Recovery rejects earlier weight-state schemas and legacy
metadata-only upsert payloads. Upgrade readers before enabling writers.

Batch-OpLog snapshots containing weight state use a version-2 manifest with a
checksummed weight-state artifact captured at the same replay cursor as object
and segment metadata. Clusters with no weight records or allocated weight IDs
continue to emit version-1 snapshots.
Recovery validates and restores that state before applying the remaining OpLog.
The snapshot validator, pruning coordinator, and garbage collector require the
artifact to be intact before allowing log reclamation. Version-1 snapshots
remain readable and restore empty weight state; they cannot recover weight
history that was already omitted and compacted.

Weight mutations wait for durable publication or a terminal writer error,
without a separate publication timeout. A terminal failure cannot be followed
by a late in-memory publication of the same request. A shutdown error does not
prove that an in-flight write is absent from the durable log; recovery may
still replay it, so callers must query the revision before retrying an
uncertain operation.

After restoration, reconciliation resumes target import, base-lease drain, or
base deletion from the stored replacement phase. Replay cannot lower the
committed watermark or create another successor for the lineage.

Clusters using HA with the etcd batch OpLog have two rollout gates:

1. Enable `weight_management_oplog_capability_confirmed` after all standbys
   support weight metadata and lease entries (OpTypes 8–11).
2. Enable `weight_lineage_oplog_capability_confirmed` after all standbys
   support `WEIGHT_LINEAGE_UPSERT` (OpType 13). Upserts require both flags.

Disabling a flag blocks new mutations but leaves existing state intact.
Standbys must still understand the persisted OpLog and snapshot formats.

## Serving-System Boundary

Store owns durable revision discovery, readable-residency state, leases, and
safe reclamation. Its lineage watermark is not a serving-active pointer.
SGLang or another runtime owns live GPU addresses, runtime
bindings, allocation guards, and worker-local snapshot generations. Slime,
Kubernetes, Ray, or another serving control plane owns multi-worker activation,
traffic switching, and rollback. Store does not choose a globally active
serving revision.

## Public API Boundary

Use `weight_put` and `weight_upsert` for managed revisions. Retain the
writer's `WeightRevisionIdentity` for `weight_get`, `weight_get_metadata`,
`weight_update_policy`, `weight_migrate` and `weight_remove`. Use
`weight_list` for discovery.

The existing `begin_weight_snapshot` writer and `load_manifest`, `plan_load`
and `load` methods still support manifest-only snapshots. These snapshots
have no managed revision metadata. Publish them with `weight_put` to use
revision discovery, leases or migration.

Sparse-update RFCs [#3747](https://github.com/kvcache-ai/Mooncake/issues/3747)
and [#3953](https://github.com/kvcache-ai/Mooncake/issues/3953) can feed this
lifecycle through an adapter that materializes a new complete generation. A
delta-backed revision that directly depends on base payloads needs a separate
design for dependency leases, base retention, chain depth, and compaction.
