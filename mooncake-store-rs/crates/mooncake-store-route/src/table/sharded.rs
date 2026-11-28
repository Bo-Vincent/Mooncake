use std::borrow::Borrow;
use std::collections::hash_map::{Entry, RandomState};
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};

const SHARD_COUNT: usize = 64;

// The authority lock still protects every shard and its associated route indexes.
pub(super) struct ShardedMap<K, V> {
    shards: [HashMap<K, V>; SHARD_COUNT],
    routing: RandomState,
}

impl<K, V> Default for ShardedMap<K, V> {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| HashMap::new()),
            routing: RandomState::new(),
        }
    }
}

impl<K: Eq + Hash, V> ShardedMap<K, V> {
    fn shard_index<Q: Hash + ?Sized>(&self, key: &Q) -> usize {
        self.routing.hash_one(key) as usize % SHARD_COUNT
    }

    pub(super) fn get<Q: Eq + Hash + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.shards[self.shard_index(key)].get(key)
    }

    pub(super) fn get_mut<Q: Eq + Hash + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        let index = self.shard_index(key);
        self.shards[index].get_mut(key)
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let index = self.shard_index(&key);
        self.shards[index].insert(key, value)
    }

    pub(super) fn remove<Q: Eq + Hash + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let index = self.shard_index(key);
        self.shards[index].remove(key)
    }

    pub(super) fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        let index = self.shard_index(&key);
        self.shards[index].entry(key)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.shards.iter().flat_map(|shard| shard.values())
    }

    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.shards.iter().flat_map(|shard| shard.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharded_map_preserves_borrowed_lookup_updates_and_removal_across_growth() {
        let mut map = ShardedMap::default();
        for index in 0..4096 {
            assert_eq!(map.insert(format!("route-{index}"), index), None);
        }
        assert_eq!(
            map.shards.iter().filter(|shard| !shard.is_empty()).count(),
            SHARD_COUNT
        );
        assert_eq!(
            map.values().copied().sum::<usize>(),
            (0..4096).sum::<usize>()
        );

        for index in 0..4096 {
            let key = format!("route-{index}");
            assert_eq!(map.get(key.as_str()), Some(&index));
            *map.get_mut(key.as_str()).unwrap() += 1;
            *map.entry(key.clone()).or_default() += 1;
            assert_eq!(map.insert(key.clone(), index), Some(index + 2));
            assert_eq!(map.remove(key.as_str()), Some(index));
            assert_eq!(map.get(key.as_str()), None);
        }
        assert_eq!(map.values().count(), 0);
    }
}
