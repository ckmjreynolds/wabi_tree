use core::borrow::Borrow;
use core::ops::RangeBounds;

use smallvec::SmallVec;

use super::handle::Handle;
use super::size::Size;

#[cfg(test)]
pub(crate) const ORDER: usize = 16;
#[cfg(not(test))]
pub(crate) const ORDER: usize = 128;

pub(crate) const MAX_CHILDREN: usize = ORDER;
pub(crate) const MIN_CHILDREN: usize = ORDER.div_ceil(2);
pub(crate) const MAX_KEYS: usize = MAX_CHILDREN - 1;
pub(crate) const MIN_INTERNAL_KEYS: usize = MIN_CHILDREN - 1;
pub(crate) const MIN_LEAF_KEYS: usize = MAX_KEYS.div_ceil(2);

// Test builds use a smaller `ORDER`, which keeps the variants below the lint's threshold.
#[cfg_attr(
    not(test),
    expect(
        clippy::large_enum_variant,
        reason = "boxing the larger `Internal` would add an allocation and a pointer chase to every descent"
    )
)]
#[derive(Clone)]
pub(crate) enum Node<K> {
    Internal(InternalNode<K>),
    Leaf(LeafNode<K>),
}

// B+Tree: Internal nodes store separator keys and child handles.
#[derive(Clone)]
pub(crate) struct InternalNode<K> {
    // The number of key/value pairs in the subtree rooted at this node.
    size: Size,
    // Separator keys satisfy child[i].max_key() <= key[i] < child[i + 1].min_key(). A separator
    // starts out equal to its left child's max key and may go stale after a removal.
    // +1 allows for more ergonomic split operations.
    keys: SmallVec<[K; MAX_KEYS + 1]>,
    children: SmallVec<[Handle; MAX_CHILDREN + 1]>,
    // Sizes of each child subtree, for order-statistic operations.
    child_sizes: SmallVec<[Size; MAX_CHILDREN + 1]>,
}

// B+Tree: Leaf nodes store keys and value handles.
#[derive(Clone)]
pub(crate) struct LeafNode<K> {
    prev: Option<Handle>,
    next: Option<Handle>,
    // +1 allows for more ergonomic split operations.
    keys: SmallVec<[K; MAX_KEYS + 1]>,
    values: SmallVec<[Handle; MAX_KEYS + 1]>,
}

/// Result of searching for a key in a node.
pub(crate) enum SearchResult {
    /// Key was found at the given index.
    Found(usize),
    /// Key was not found; index is where it would be inserted.
    NotFound(usize),
}

impl<K> Node<K> {
    /// Creates a new empty leaf node.
    #[cfg(test)]
    pub(crate) fn new_leaf() -> Self {
        Node::Leaf(LeafNode::new())
    }

    /// Creates a new empty internal node.
    #[cfg(test)]
    pub(crate) fn new_internal() -> Self {
        Node::Internal(InternalNode::new())
    }

    /// Returns true if this is a leaf node.
    #[cfg(test)]
    pub(crate) fn is_leaf(&self) -> bool {
        matches!(self, Node::Leaf(_))
    }

    /// Returns true if this is an internal node.
    #[cfg(test)]
    pub(crate) fn is_internal(&self) -> bool {
        matches!(self, Node::Internal(_))
    }

    /// Returns the leaf node, panicking if this is not a leaf.
    pub(crate) fn as_leaf(&self) -> &LeafNode<K> {
        match self {
            Node::Leaf(leaf) => leaf,
            Node::Internal(_) => panic!("expected leaf node"),
        }
    }

    /// Returns the leaf node by value, panicking if this is not a leaf.
    pub(crate) fn into_leaf(self) -> LeafNode<K> {
        match self {
            Node::Leaf(leaf) => leaf,
            Node::Internal(_) => panic!("expected leaf node"),
        }
    }

    /// Returns the internal node by value, panicking if this is not internal.
    pub(crate) fn into_internal(self) -> InternalNode<K> {
        match self {
            Node::Internal(internal) => internal,
            Node::Leaf(_) => panic!("expected internal node"),
        }
    }

    /// How full the node is: its keys if a leaf, its children if internal.
    pub(crate) fn fill(&self) -> usize {
        match self {
            Node::Internal(internal) => internal.child_count(),
            Node::Leaf(leaf) => leaf.key_count(),
        }
    }

    /// Returns true if this node can lend an entry to a sibling without becoming underfull.
    pub(crate) fn can_lend(&self) -> bool {
        match self {
            Node::Internal(internal) => internal.can_lend(),
            Node::Leaf(leaf) => leaf.can_lend(),
        }
    }

    /// Returns the leaf node mutably, panicking if this is not a leaf.
    pub(crate) fn as_leaf_mut(&mut self) -> &mut LeafNode<K> {
        match self {
            Node::Leaf(leaf) => leaf,
            Node::Internal(_) => panic!("expected leaf node"),
        }
    }

    /// Returns the internal node, panicking if this is not internal.
    pub(crate) fn as_internal(&self) -> &InternalNode<K> {
        match self {
            Node::Internal(internal) => internal,
            Node::Leaf(_) => panic!("expected internal node"),
        }
    }

    /// Returns the internal node mutably, panicking if this is not internal.
    pub(crate) fn as_internal_mut(&mut self) -> &mut InternalNode<K> {
        match self {
            Node::Internal(internal) => internal,
            Node::Leaf(_) => panic!("expected internal node"),
        }
    }

    /// Returns the number of keys in this node.
    #[cfg(test)]
    pub(crate) fn key_count(&self) -> usize {
        match self {
            Node::Internal(internal) => internal.key_count(),
            Node::Leaf(leaf) => leaf.key_count(),
        }
    }
    /// Returns true if any of the node's buffers outgrew its inline capacity and moved to the
    /// heap. A node never holds more than one entry over its maximum, so this should not happen.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn spilled(&self) -> bool {
        match self {
            Node::Internal(n) => n.keys.spilled() || n.children.spilled() || n.child_sizes.spilled(),
            Node::Leaf(n) => n.keys.spilled() || n.values.spilled(),
        }
    }

    /// Returns the number of key/value pairs in the subtree rooted at this node.
    pub(crate) fn subtree_size(&self) -> Size {
        match self {
            Node::Internal(internal) => internal.size(),
            Node::Leaf(leaf) => Size::from_usize(leaf.key_count()),
        }
    }
}

impl<K> InternalNode<K> {
    /// Creates a new empty internal node.
    pub(crate) fn new() -> Self {
        Self { size: Size::ZERO, keys: SmallVec::new(), children: SmallVec::new(), child_sizes: SmallVec::new() }
    }

    /// Returns the number of keys in this node.
    pub(crate) fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// Returns the number of children in this node.
    pub(crate) fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Returns true if this node has room for more keys.
    #[cfg(test)]
    pub(crate) fn has_room(&self) -> bool {
        self.keys.len() < MAX_KEYS
    }

    /// Returns true if this node is below minimum capacity and needs rebalancing.
    pub(crate) fn is_underfull(&self) -> bool {
        self.keys.len() < MIN_INTERNAL_KEYS
    }

    /// Returns true if this node can lend a key to a sibling.
    pub(crate) fn can_lend(&self) -> bool {
        self.keys.len() > MIN_INTERNAL_KEYS
    }

    /// Returns the total size (number of key/value pairs) in subtree.
    pub(crate) fn size(&self) -> Size {
        self.size
    }

    /// Sets the total size of this subtree.
    pub(crate) fn set_size(&mut self, size: Size) {
        self.size = size;
    }

    /// Recalculates and updates the size from child sizes.
    pub(crate) fn update_size(&mut self) {
        let total: usize = self.child_sizes.iter().map(|s| s.to_usize()).sum();
        self.size = Size::from_usize(total);
    }

    /// Returns the key at the given index.
    #[inline]
    pub(crate) fn key(&self, index: usize) -> &K {
        &self.keys[index]
    }

    /// Returns all keys.
    #[cfg(test)]
    pub(crate) fn keys(&self) -> &[K] {
        &self.keys
    }

    /// Returns the child handle at the given index.
    #[inline]
    pub(crate) fn child(&self, index: usize) -> Handle {
        self.children[index]
    }

    /// Returns all children.
    #[cfg(test)]
    pub(crate) fn children(&self) -> &[Handle] {
        &self.children
    }

    /// Returns all children mutably.
    #[cfg(test)]
    pub(crate) fn children_mut(&mut self) -> &mut SmallVec<[Handle; MAX_CHILDREN + 1]> {
        &mut self.children
    }

    /// Returns the size of the child at the given index.
    #[inline]
    pub(crate) fn child_size(&self, index: usize) -> Size {
        self.child_sizes[index]
    }

    /// Sets the size of the child at the given index.
    pub(crate) fn set_child_size(&mut self, index: usize, size: Size) {
        self.child_sizes[index] = size;
    }

    /// Returns all child sizes.
    pub(crate) fn child_sizes(&self) -> &[Size] {
        &self.child_sizes
    }

    /// Searches for the child index that might contain the given key.
    /// Returns the index of the child to descend into.
    #[inline]
    pub(crate) fn search_child<Q>(&self, key: &Q) -> usize
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        // Keys[i] is an upper bound on the keys in child[i] (and below every key in child[i + 1]),
        // so we find first key >= search key.
        // Binary search returns Ok(i) if found, or Err(i) where i is insertion point.
        // In both cases, i is the correct child index.
        match self.keys.binary_search_by(|k| k.borrow().cmp(key)) {
            Ok(idx) | Err(idx) => idx,
        }
    }

    /// Inserts a key and child at the given position.
    pub(crate) fn insert_child(&mut self, index: usize, key: K, child: Handle, child_size: Size) {
        self.keys.insert(index, key);
        self.children.insert(index + 1, child);
        self.child_sizes.insert(index + 1, child_size);
    }

    /// Removes a key and child at the given position.
    /// Returns the removed key and child handle.
    pub(crate) fn remove_child(&mut self, index: usize) -> (K, Handle, Size) {
        let key = self.keys.remove(index);
        let child = self.children.remove(index + 1);
        let size = self.child_sizes.remove(index + 1);
        (key, child, size)
    }

    /// Pushes a key and child to the end.
    pub(crate) fn push_child(&mut self, key: K, child: Handle, child_size: Size) {
        self.keys.push(key);
        self.children.push(child);
        self.child_sizes.push(child_size);
    }

    /// Pushes a child to the front, with the key separating it from the old first child.
    pub(crate) fn push_child_front(&mut self, key: K, child: Handle, child_size: Size) {
        self.keys.insert(0, key);
        self.children.insert(0, child);
        self.child_sizes.insert(0, child_size);
    }

    /// Gives an empty node its first child, the one before any keys.
    pub(crate) fn set_first_child(&mut self, child: Handle, child_size: Size) {
        debug_assert!(self.children.is_empty(), "`set_first_child()` - node already has children");
        self.children.push(child);
        self.child_sizes.push(child_size);
    }

    /// Updates a separator key at the given index.
    pub(crate) fn set_key(&mut self, index: usize, key: K) {
        self.keys[index] = key;
    }

    /// Pops the last key and child.
    pub(crate) fn pop_child(&mut self) -> Option<(K, Handle, Size)> {
        let key = self.keys.pop()?;
        let child = self.children.pop().expect("an internal node has one more child than keys");
        let size = self.child_sizes.pop().expect("every child has a recorded size");
        Some((key, child, size))
    }

    /// Pops the first child and the key that separated it from the next one.
    pub(crate) fn pop_child_front(&mut self) -> Option<(K, Handle, Size)> {
        if self.keys.is_empty() {
            None
        } else {
            let key = self.keys.remove(0);
            let child = self.children.remove(0);
            let size = self.child_sizes.remove(0);
            Some((key, child, size))
        }
    }

    /// Splits this node at the midpoint. Returns (`median_key`, `new_node`).
    /// The new node contains the right half of the children.
    pub(crate) fn split(&mut self) -> (K, InternalNode<K>) {
        let mid = self.keys.len() / 2;

        // Create the right node with keys[mid+1..] and children[mid+1..]
        let mut right = InternalNode::new();

        // Move keys after median to right node
        right.keys = self.keys.drain(mid + 1..).collect();

        // Move children after median to right node
        right.children = self.children.drain(mid + 1..).collect();
        right.child_sizes = self.child_sizes.drain(mid + 1..).collect();

        // Pop the median key
        let median_key = self.keys.pop().expect("the median key is left after draining the keys above it");

        // Update sizes
        self.update_size();
        right.update_size();

        (median_key, right)
    }

    /// Merges with a right sibling, given the separator key from parent.
    pub(crate) fn merge_with_right(&mut self, separator: K, mut right: InternalNode<K>) {
        self.keys.push(separator);
        self.keys.append(&mut right.keys);
        self.children.append(&mut right.children);
        self.child_sizes.append(&mut right.child_sizes);
        self.update_size();
    }

    /// Replaces the separator key at `index`, returning the old one.
    pub(crate) fn replace_key(&mut self, index: usize, key: K) -> K {
        core::mem::replace(&mut self.keys[index], key)
    }

    /// Keeps only the first `count` children (and the separators between them).
    pub(crate) fn truncate_children(&mut self, count: usize) {
        self.keys.truncate(count - 1);
        self.children.truncate(count);
        self.child_sizes.truncate(count);
        self.update_size();
    }

    /// Drops the first `count` children and the separators that follow them.
    pub(crate) fn drop_front_children(&mut self, count: usize) {
        self.keys.drain(..count);
        self.children.drain(..count);
        self.child_sizes.drain(..count);
        self.update_size();
    }

    /// Removes the last `count` children, with the separators between them. Also returns the
    /// key before them, the new max of what remains: this node's new separator in its parent.
    pub(crate) fn take_back(&mut self, count: usize) -> (K, MovedChildren<K>) {
        let child_count = self.children.len();
        let mut keys: SmallVec<[K; MAX_KEYS + 1]> = self.keys.drain(child_count - count - 1..).collect();
        let new_max = keys.remove(0);
        let moved = MovedChildren {
            keys,
            children: self.children.drain(child_count - count..).collect(),
            child_sizes: self.child_sizes.drain(child_count - count..).collect(),
        };
        self.update_size();
        (new_max, moved)
    }

    /// Removes the first `count` children, with the separators between them. Also returns the
    /// key after them, their max: the new separator in the parent of whichever node receives
    /// them.
    pub(crate) fn take_front(&mut self, count: usize) -> (K, MovedChildren<K>) {
        let mut keys: SmallVec<[K; MAX_KEYS + 1]> = self.keys.drain(..count).collect();
        let max = keys.pop().expect("`take_front()` - moved at least one child");
        let moved = MovedChildren {
            keys,
            children: self.children.drain(..count).collect(),
            child_sizes: self.child_sizes.drain(..count).collect(),
        };
        self.update_size();
        (max, moved)
    }

    /// Puts `moved` in front of the existing children. `separator` is the max of the last moved
    /// child, which now separates it from the old first child.
    pub(crate) fn prepend(&mut self, mut moved: MovedChildren<K>, separator: K) {
        moved.keys.push(separator);
        self.keys.insert_many(0, moved.keys);
        self.children.insert_many(0, moved.children);
        self.child_sizes.insert_many(0, moved.child_sizes);
        self.update_size();
    }

    /// Puts `moved` after the existing children. `separator` is the max of the current last
    /// child, which now separates it from the first moved child.
    pub(crate) fn extend(&mut self, separator: K, moved: MovedChildren<K>) {
        self.keys.push(separator);
        self.keys.extend(moved.keys);
        self.children.extend(moved.children);
        self.child_sizes.extend(moved.child_sizes);
        self.update_size();
    }
}

/// Children moved between internal siblings, with the separators between them.
pub(crate) struct MovedChildren<K> {
    keys: SmallVec<[K; MAX_KEYS + 1]>,
    children: SmallVec<[Handle; MAX_CHILDREN + 1]>,
    child_sizes: SmallVec<[Size; MAX_CHILDREN + 1]>,
}

/// Entries moved out of a leaf: keys and their value handles.
pub(crate) type LeafEntries<K> = (SmallVec<[K; MAX_KEYS + 1]>, SmallVec<[Handle; MAX_KEYS + 1]>);

impl<K> LeafNode<K> {
    /// Creates a new empty leaf node.
    pub(crate) fn new() -> Self {
        Self { prev: None, next: None, keys: SmallVec::new(), values: SmallVec::new() }
    }

    /// Returns the number of keys in this node.
    pub(crate) fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// Returns true if this node has room for more keys.
    #[cfg(test)]
    pub(crate) fn has_room(&self) -> bool {
        self.keys.len() < MAX_KEYS
    }

    /// Returns true if this node is below minimum capacity and needs rebalancing.
    pub(crate) fn is_underfull(&self) -> bool {
        self.keys.len() < MIN_LEAF_KEYS
    }

    /// Returns true if this node can lend a key to a sibling without going below minimum.
    pub(crate) fn can_lend(&self) -> bool {
        self.keys.len() > MIN_LEAF_KEYS
    }

    /// Returns the previous leaf handle.
    pub(crate) fn prev(&self) -> Option<Handle> {
        self.prev
    }

    /// Sets the previous leaf handle.
    pub(crate) fn set_prev(&mut self, prev: Option<Handle>) {
        self.prev = prev;
    }

    /// Returns the next leaf handle.
    pub(crate) fn next(&self) -> Option<Handle> {
        self.next
    }

    /// Sets the next leaf handle.
    pub(crate) fn set_next(&mut self, next: Option<Handle>) {
        self.next = next;
    }

    /// Returns the key at the given index.
    #[inline]
    pub(crate) fn key(&self, index: usize) -> &K {
        &self.keys[index]
    }

    /// Returns all keys.
    #[cfg(test)]
    pub(crate) fn keys(&self) -> &[K] {
        &self.keys
    }

    /// Returns the value handle at the given index.
    #[inline]
    pub(crate) fn value(&self, index: usize) -> Handle {
        self.values[index]
    }

    /// Returns all value handles.
    #[cfg(test)]
    pub(crate) fn values(&self) -> &[Handle] {
        &self.values
    }

    /// Returns the last key, if any.
    pub(crate) fn last_key(&self) -> Option<&K> {
        self.keys.last()
    }

    /// Searches for a key in this leaf.
    #[inline]
    pub(crate) fn search<Q>(&self, key: &Q) -> SearchResult
    where
        K: Borrow<Q>,
        Q: ?Sized + Ord,
    {
        match self.keys.binary_search_by(|k| k.borrow().cmp(key)) {
            Ok(idx) => SearchResult::Found(idx),
            Err(idx) => SearchResult::NotFound(idx),
        }
    }

    /// Inserts a key and value at the given position.
    pub(crate) fn insert(&mut self, index: usize, key: K, value: Handle) {
        self.keys.insert(index, key);
        self.values.insert(index, value);
    }

    /// Removes the key and value at the given position.
    /// Returns the removed key and value handle.
    pub(crate) fn remove(&mut self, index: usize) -> (K, Handle) {
        let key = self.keys.remove(index);
        let value = self.values.remove(index);
        (key, value)
    }

    /// Sets the value handle at the given index.
    #[cfg(test)]
    pub(crate) fn set_value(&mut self, index: usize, value: Handle) {
        self.values[index] = value;
    }

    /// Pushes a key and value to the end.
    pub(crate) fn push(&mut self, key: K, value: Handle) {
        self.keys.push(key);
        self.values.push(value);
    }

    /// Pushes a key and value to the front.
    pub(crate) fn push_front(&mut self, key: K, value: Handle) {
        self.keys.insert(0, key);
        self.values.insert(0, value);
    }

    /// Pops the last key and value.
    pub(crate) fn pop(&mut self) -> Option<(K, Handle)> {
        let key = self.keys.pop()?;
        let value = self.values.pop().expect("a leaf has as many values as keys");
        Some((key, value))
    }

    /// Pops the first key and value.
    pub(crate) fn pop_front(&mut self) -> Option<(K, Handle)> {
        if self.keys.is_empty() {
            None
        } else {
            let key = self.keys.remove(0);
            let value = self.values.remove(0);
            Some((key, value))
        }
    }

    /// Splits this leaf at the midpoint. Returns (`split_key`, `new_node`).
    /// The `split_key` is the last key in the left (current) node.
    pub(crate) fn split(&mut self) -> (K, LeafNode<K>)
    where
        K: Clone,
    {
        // The split key is the last key in the left node (for B+tree separator). Clone it before
        // moving anything, so a panicking `K::clone` leaves this leaf intact.
        let mid = self.keys.len() / 2;
        let split_key = self.keys[mid - 1].clone();
        let mut right = LeafNode::new();
        right.keys = self.keys.drain(mid..).collect();
        right.values = self.values.drain(mid..).collect();
        (split_key, right)
    }

    /// Merges with a right sibling.
    pub(crate) fn merge_with_right(&mut self, mut right: LeafNode<K>) {
        self.keys.append(&mut right.keys);
        self.values.append(&mut right.values);
        self.next = right.next;
    }

    /// Replaces the key at `index` with one that compares equal, returning the old one.
    pub(crate) fn replace_key(&mut self, index: usize, key: K) -> K {
        core::mem::replace(&mut self.keys[index], key)
    }

    /// Removes the entries in `range`, yielding each key with its value handle.
    pub(crate) fn drain<R: RangeBounds<usize> + Clone>(&mut self, range: R) -> impl Iterator<Item = (K, Handle)> + '_ {
        self.keys.drain(range.clone()).zip(self.values.drain(range))
    }

    /// Removes and returns the entries from `at` onward.
    pub(crate) fn take_tail(&mut self, at: usize) -> LeafEntries<K> {
        (self.keys.drain(at..).collect(), self.values.drain(at..).collect())
    }

    /// Removes and returns the entries before `at`.
    pub(crate) fn take_head(&mut self, at: usize) -> LeafEntries<K> {
        (self.keys.drain(..at).collect(), self.values.drain(..at).collect())
    }

    /// Puts `entries` in front of the existing ones.
    pub(crate) fn prepend(&mut self, (keys, values): LeafEntries<K>) {
        self.keys.insert_many(0, keys);
        self.values.insert_many(0, values);
    }

    /// Puts `entries` after the existing ones.
    pub(crate) fn extend(&mut self, (keys, values): LeafEntries<K>) {
        self.keys.extend(keys);
        self.values.extend(values);
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn h(i: usize) -> Handle {
        Handle::from_index(i)
    }

    #[test]
    fn node_constructors_and_predicates() {
        let leaf_node: Node<i32> = Node::new_leaf();
        assert!(leaf_node.is_leaf());
        assert!(!leaf_node.is_internal());
        assert_eq!(leaf_node.key_count(), 0);

        let internal_node: Node<i32> = Node::new_internal();
        assert!(internal_node.is_internal());
        assert!(!internal_node.is_leaf());
        assert_eq!(internal_node.key_count(), 0);
    }

    #[test]
    #[should_panic(expected = "expected leaf node")]
    fn as_leaf_panics_on_internal() {
        let internal_node: Node<i32> = Node::new_internal();
        let _ = internal_node.as_leaf();
    }

    #[test]
    #[should_panic(expected = "expected internal node")]
    fn as_internal_panics_on_leaf() {
        let leaf_node: Node<i32> = Node::new_leaf();
        let _ = leaf_node.as_internal();
    }

    #[test]
    #[should_panic(expected = "expected leaf node")]
    fn into_leaf_panics_on_internal() {
        let internal_node: Node<i32> = Node::new_internal();
        let _ = internal_node.into_leaf();
    }

    #[test]
    #[should_panic(expected = "expected internal node")]
    fn into_internal_panics_on_leaf() {
        let leaf_node: Node<i32> = Node::new_leaf();
        let _ = leaf_node.into_internal();
    }

    #[test]
    #[should_panic(expected = "expected leaf node")]
    fn as_leaf_mut_panics_on_internal() {
        let mut internal_node: Node<i32> = Node::new_internal();
        let _ = internal_node.as_leaf_mut();
    }

    #[test]
    #[should_panic(expected = "expected internal node")]
    fn as_internal_mut_panics_on_leaf() {
        let mut leaf_node: Node<i32> = Node::new_leaf();
        let _ = leaf_node.as_internal_mut();
    }

    #[test]
    fn internal_accessors_and_empty_pops() {
        let mut internal: InternalNode<i32> = InternalNode::new();
        assert!(internal.has_room());
        assert!(internal.is_underfull());
        assert!(!internal.can_lend());
        assert_eq!(internal.pop_child(), None);
        assert_eq!(internal.pop_child_front(), None);

        internal.set_first_child(h(0), Size::from_usize(1));
        internal.push_child(10, h(1), Size::from_usize(2));
        internal.update_size();

        assert_eq!(internal.child_count(), 2);
        assert_eq!(internal.keys(), &[10]);
        assert_eq!(internal.children(), &[h(0), h(1)]);
        assert_eq!(internal.child_sizes().len(), 2);
        assert_eq!(internal.child_size(0).to_usize(), 1);

        // Exercise the mutable children accessor.
        let children_mut = internal.children_mut();
        assert_eq!(children_mut.len(), 2);
        children_mut[0] = h(2);
        assert_eq!(internal.child(0), h(2));
    }

    #[test]
    fn leaf_accessors_and_empty_pops() {
        let mut leaf: LeafNode<i32> = LeafNode::new();
        assert!(leaf.has_room());
        assert!(leaf.is_underfull());
        assert!(!leaf.can_lend());
        assert_eq!(leaf.pop(), None);
        assert_eq!(leaf.pop_front(), None);
        assert_eq!(leaf.keys(), &[]);
        assert_eq!(leaf.values(), &[]);

        leaf.push(1, h(3));
        leaf.push(2, h(4));
        leaf.push_front(0, h(5));
        assert_eq!(leaf.keys(), &[0, 1, 2]);
        assert_eq!(leaf.values(), &[h(5), h(3), h(4)]);
        assert_eq!(leaf.last_key(), Some(&2));

        leaf.set_value(1, h(6));
        assert_eq!(leaf.value(1), h(6));
    }
}
