/**
 * A
 * A binary search tree with insert, search, delete, inOrderOrder
 * traversal, and height methods.
 */
class BinarySearchTree {
  private root: TreeNode | null = null;

  /** Insert a value into the tree. */
  insert(value: number): void {
    this.root = this._insert(this.root, value);
  }

  private _insert(node: TreeNode | null, value: number): TreeNode {
    if (node === null) {
      return new TreeNode(value);
    }

    if (value < node.value) {
      node.left = this._insert(node.left, value);
    } else if (value > node.value) {
      node.right = this._insert(node.right, value);
    }

    return node;
  }

  /** Search for a value in the tree. */
  search(value: number): boolean {
    return this._search(this.root, value);
  }

  private _search(node: TreeNode | null, value: number): boolean {
    if (node === null) {
      return false;
    }

    if (value === node.value) {
      return true;
    }

    if (value < node.value) {
      return this._search(node.left, value);
    } else {
      return this._search(node.right, value);
    }
  }

  /** Delete a value from the tree. */
  delete(value: number): void {
    this.root = this._delete(this.root, value);
  }

  private _delete(node: TreeNode | null, value: number): TreeNode | null {
    if (node === null) {
      return null;
    }

    if (value < node.value) {
      node.left = this._delete(node.left, value);
      return node;
    } else if (value > node.value) {
      node.right = this._delete(node.right, value);
      return node;
    }

    if (node.left === null) {
      return node.right;
    }

    if (node.right === null) {
      return node.left;
    }

    const successor = this._findMin(node.right);
    node.value = successor.value;
    node.right = this._delete(node.right, successor.value);

    return node;
  }

  private _findMin(node: TreeNode): TreeNode {
    while (node.left !== null)
      node = node.left;

    return node;
  }

  /** Traverse the tree in-order and return the values in ascending order. */
  inOrderTraversal(): number[] {
    const result: number[] = [];
    this._inOrder

