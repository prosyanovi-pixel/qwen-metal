/**
 * Represents a
 * @property {number} key - The numeric key of the node.
 * @property {TreeNode | null} left - Pointer to the left child.
 * @property {TreeNode | null} right - Pointer to the right child.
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

  /** Inserts a value into the binary search tree. */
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

  /** Searches for a
   * @param {number} key - The key to search for.
   * @returns {boolean} - `true` if the key is found, `false` otherwise.
   */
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
    } else {
      return this._search(node.right, key);
    }
  }

  /** Deletes a value from the binary search tree. */
  delete(key: number): void {
    this.root = this._delete(this.root, key);
  }

  private _delete(node: TreeNode | null, key: number): TreeNode | null {
    if (node === null) {
      return null;
    }

    if (key < node.key) {
      node.left = this._delete(node.left, key);
    } else if (key > node.key) {
      node.right = this._delete(node.right, key);
    } else {
      if (node.left === null)  {
        return node.right;
      } else if (node.right === null) {
        return node.left;
      }

      const successor = this._findMin(node.right);
      node.key = successor.key;
      node.right = this._delete(node.right, successor.key);
    }

    return node;
  }

  private _findMin(node: TreeNode | null): TreeNode {
    while (node.left !== null)  {
      node = node.left;
    }
    return node;
  }

  /** Performs an in-order traversal of the binary search tree and returns the keys
   * numbers in ascending order.
   * @returns {number[]}
   */
  inOrderTraversal(): number[] {
    const result: number[] = [];
    this._inOrder

