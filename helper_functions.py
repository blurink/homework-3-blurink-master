"""Helper functions for HW3"""
import numpy as np
from copy import deepcopy
from matplotlib.axes import Axes


class Node:
    def __init__(
        self,
        name: str,
        left: "Node",
        left_distance: float,
        right: "Node",
        right_distance: float,
        confidence: float = None,
    ):
        """A node in a binary tree produced by neighbor joining algorithm.

        Parameters
        ----------
        name: str
            Name of the node.
        left: Node
            Left child.
        left_distance: float
            The distance to the left child.
        right: Node
            Right child.
        right_distance: float
            The distance to the right child.
        confidence: float
            The confidence level of the split determined by the bootstrap method.
            Only used if you implement Bonus Problem 1.

        Notes
        -----
        The current public API needs to remain as it is, i.e., don't change the
        names of the properties in the template, as the tests expect this kind
        of structure. However, feel free to add any methods/properties/attributes
        that you might need in your tree construction.

        """
        self.name = name
        self.left = left
        self.left_distance = left_distance
        self.right = right
        self.right_distance = right_distance
        self.confidence = confidence
        self.depth = None

    def __str__(self):
        return self.name
    
    def get_children(self):
        if self.left and self.right: return [self.right, self.left]
        elif self.left: return [self.left]
        elif self.right: return [self.right]
        else: return []

    def size(self):
        if self.left and self.right: return self.right.size() + self.left.size() + 1
        elif self.left: return self.left.size() + 1
        elif self.right: return self.right.size() + 1
        else: return 1

    def leaf_num(self):
        if self.left and self.right: return self.right.leaf_num() + self.left.leaf_num()
        else: return 1

    def get_nodes(self) -> list:
        if self.left and self.right: 
            l = self.left.get_nodes()
            l.append(self)
            l.extend(self.right.get_nodes())
            return l
        else: return [self]

    def set_depth(self):
        if self.left and self.right:
            if not self.depth: self.depth = 0
            self.left.depth = self.depth + 1
            self.right.depth = self.depth + 1
            self.left.set_depth()
            self.right.set_depth()

    def set_order(self):

        def traverse(tree, c):
            if not tree.left and not tree.right:
                tree.order = c
                c = c + 1
                return c
            else:
                tree.order = -1
                c = traverse(tree.left, c)
                return traverse(tree.right, c)

        traverse(self, 0)


def neighbor_joining(distances: np.ndarray, labels: list) -> Node:
    """The Neighbor-Joining algorithm.

    For the same results as in the later test dendrograms;
    add new nodes to the end of the list/matrix and
    in case of ties, use np.argmin to choose the joining pair.

    Parameters
    ----------
    distances: np.ndarray
        A 2d square, symmetric distance matrix containing distances between
        data points. The diagonal entries should always be zero; d(x, x) = 0.
    labels: list
        A list of labels corresponding to entries in the distances matrix.
        Use them to set names of nodes.

    Returns
    -------
    Node
        A root node of the neighbor joining tree.

    """
    distances = distances.copy()
    nodes = [Node(label, None, np.nan, None, np.nan, np.nan) for label in labels]
    n = len(labels)

    while (n > 2):
        s0 = np.sum(distances, 1, keepdims=True)
        q = distances * (n - 2) - s0 - s0.T + np.diag(np.array([np.inf] * n))
        x, y = np.argmin(q) // n, np.argmin(q) % n
        assert x != y
        print(x, y)
        dx = distances[x, y] / 2 + np.sum(distances[x, :] - distances[y, :]) / (2 * n - 4)
        dy = distances[x, y] - dx
        d = np.array([(distances[x, k] + distances[k, y] - distances[x, y]) / 2 for k in range(n) if k != x and k != y], ndmin=2)
        node = Node("", nodes[x], dx, nodes[y], dy, 0)
        nodes.pop(max(x, y))
        nodes.pop(min(x, y))
        nodes.insert(0, node)
        distances = np.delete(distances, [x, y], axis = 0)
        distances = np.delete(distances, [x, y], axis = 1)
        distances = np.concatenate((d, distances), axis = 0)
        d = np.hstack(([[0]], d)).T
        distances = np.concatenate((d, distances), axis = 1)
        n = n - 1
    return Node("root", nodes[0], distances[0, 1] / 2, nodes[1], distances[0, 1] / 2, 0)


def plot_nj_tree(tree: Node, ax: Axes = None, **kwargs) -> None:
    """A function for plotting neighbor joining phylogeny dendrogram.

    Parameters
    ----------
    tree: Node
        The root of the phylogenetic tree produced by `neighbor_joining(...)`.
    ax: Axes
        A matplotlib Axes object which should be used for plotting.
    kwargs
        Feel free to replace/use these with any additional arguments you need.
        But make sure your function can work without them, for testing purposes.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>>
    >>> tree = neighbor_joining(distances)
    >>> fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8, 8))
    >>> plot_nj_tree(tree=tree, ax=ax)
    >>> fig.savefig("example.png")

    """

    n = tree.leaf_num()

    tree.set_depth()
    tree.set_order()

    print(n)
    print([x.order for x in tree.get_nodes()])

    l, r = tree.left.leaf_num(), tree.right.leaf_num()

    tree.point = (0.25, l / (l + r))

    def set_points(tree : Node, x, w):
        if not tree.left and not tree.right:
            tree.point = (x + w, tree.order / (n - 1))
        else:
            set_points(tree.right, x + w, w / 2)
            set_points(tree.left, x + w, w / 2)
            _, y1 = tree.left.point
            _, y2 = tree.right.point
            tree.point = (x + w, (y1 + y2) / 2)
            
    set_points(tree.left, 0, 0.5)
    set_points(tree.right, 0, 0.5)
    nodes = tree.get_nodes()
    points = [node.point for node in nodes]
    return points


def _find_a_parent_to_node(tree: Node, node: Node) -> tuple:
    """Utility function for reroot_tree"""
    stack = [tree]

    while len(stack) > 0:

        current_node = stack.pop()
        if node.name == current_node.left.name:
            return current_node, "left"
        elif node.name == current_node.right.name:
            return current_node, "right"

        stack += [
            n for n in [current_node.left, current_node.right] if n.left is not None
        ]

    return None


def _remove_child_from_parent(parent_node: Node, child_location: str) -> None:
    """Utility function for reroot_tree"""
    setattr(parent_node, child_location, None)
    setattr(parent_node, f"{child_location}_distance", 0.0)


def reroot_tree(original_tree: Node, outgroup_node: Node) -> Node:
    """A function to create a new root and invert a tree accordingly.

    This function reroots tree with nodes in original format. If you
    added any other relational parameters to your nodes, these parameters
    will not be inverted! You can modify this implementation or create
    additional functions to fix them.

    Parameters
    ----------
    original_tree: Node
        A root node of the original tree.
    outgroup_node: Node
        A Node to set as an outgroup (already included in a tree).
        Find it by it's name and then use it as parameter.

    Returns
    -------
    Node
        Inverted tree with a new root node.
    """
    tree = deepcopy(original_tree)

    parent, child_loc = _find_a_parent_to_node(tree, outgroup_node)
    distance = getattr(parent, f"{child_loc}_distance")
    _remove_child_from_parent(parent, child_loc)

    new_root = Node("new_root", parent, distance / 2, outgroup_node, distance / 2)
    child = parent

    while tree != child:
        parent, child_loc = _find_a_parent_to_node(tree, child)

        distance = getattr(parent, f"{child_loc}_distance")
        _remove_child_from_parent(parent, child_loc)

        empty_side = "left" if child.left is None else "right"
        setattr(child, f"{empty_side}_distance", distance)
        setattr(child, empty_side, parent)

        if tree.name == parent.name:
            break
        child = parent

    other_child_loc = "right" if child_loc == "left" else "left"
    other_child_distance = getattr(parent, f"{other_child_loc}_distance")

    setattr(child, f"{empty_side}_distance", other_child_distance + distance)
    setattr(child, empty_side, getattr(parent, other_child_loc))

    return new_root


def sort_children_by_leaves(tree: Node) -> None:
    """Sort the children of a tree by their corresponding number of leaves.

    The tree can be changed inplace.

    Paramteres
    ----------
    tree: Node
        The root node of the tree.

    """
    raise NotImplementedError()


def plot_nj_tree_radial(tree: Node, ax: Axes = None, **kwargs) -> None:
    """A function for plotting neighbor joining phylogeny dendrogram
    with a radial layout.

    Parameters
    ----------
    tree: Node
        The root of the phylogenetic tree produced by `neighbor_joining(...)`.
    ax: Axes
        A matplotlib Axes object which should be used for plotting.
    kwargs
        Feel free to replace/use these with any additional arguments you need.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>>
    >>> tree = neighbor_joining(distances)
    >>> fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(8, 8))
    >>> plot_nj_tree_radial(tree=tree, ax=ax)
    >>> fig.savefig("example_radial.png")

    """
    raise NotImplementedError()