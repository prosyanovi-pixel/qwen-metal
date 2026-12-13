/**
 * A
 * Represents a
 * @param {number} key - The numeric key stored in the node.
 */
class TreeNode {
  key: number;
  left: TreeNode | null;
  right: TreeNode | null;

  constructor(key: number) {
    this.key = key;
    this.left = null;
    this.right = null;
  }
}

/**
 * Represents a
 */
class BinarySearchTree {
  private root: TreeNode | null;

  constructor() {
    this.root = null;
  }

  /** Insert a value into the tree. */
  insert(key: number): void {
    this.root = this._insert(this.root, key);
  }

  private _insert(node: TreeNode | null, key: number): TreeNode {
    if (node === null) {
      return new TreeNode(key);
    }

    if (key < node.key) {
      node.left = this._insert(node.left, key);
    } else if (key > node.key) {
      node.right = this._insert(node.right, key);
    }

    return node;
  }

  /** Search for a value in the tree. */
  search(key: number): boolean {
    return this._search(this.root, key);
  }

  private _search(node: TreeNode | null, key: number): boolean {
    if (node === null) {
      return false;
    }

    if (key === node.key) {
      return true;
    }

    if (key < node.key) {
      return this._search(node.left, key);
    }

    return this._search(node.right, key);
  }

  /** Delete a value from the tree. */
  delete(key: number): void {
    this.root = this._delete(this.root, key);
  }

  private _delete(node: TreeNode | null, key: number): TreeNode | null {
    if (node === null) {
      return null;
    }

    if (key < node.key) {
      node.left = this._delete(node.left, key);
      return node;
    } else if (key > node.key) {
      node.right = this._delete(node.right, key);
      return node;
    }

    if (node.left === null) {
      return node.right;
    }

    if (node.right === null) {
      return node.left;
    }

    const successor = this._findMin(node.right);
    node.key = successor.key;
    node.right = this._delete(node.right, successor.key);


    return node;
  }

  private _findMin(node: TreeNode): TreeNode {
    while (node.left !== null)
      node = node.left;

    return node;
  }

  /** Perform an in-order traversal of the tree. */
  inOrderTraversal(): number[] {
    return this._inOrder

