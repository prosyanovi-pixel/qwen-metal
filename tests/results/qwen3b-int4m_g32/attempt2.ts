/**
 * A binary search tree with insert, search, delete, inOrderTraversal, and height methods.
 */
class TreeNode {
  key: number;
  left: TreeNode | null = null;
  right: TreeNode | null = null;

  constructor(key: number) {
    this.key = key;
  }
}

class BinarySearchTree {
  private root: TreeNode | null = null;

  /** Insert a value, ignoring duplicates. */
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

  /** Search for a key. */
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

  /** Delete a key. */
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
      if (node.left === null) {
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

  private _findMin(node: TreeNode): TreeNode {
    while (node.left !== null) {
      node = node.left;
    }
    return node;
  }

  /** Perform an in-order traversal and return the keys in ascending order. */
  inOrderTraversal(): number[] {
    return this._inOrderTraversal(this.root);
  }

  private _inOrderTraversal(node: TreeNode | null): number[] {
    if (node === null) {
      return [];
    }

    const left = this._inOrderTraversal(node.left);
    const right = this._inOrderTraversal(node.right);
    return [...left, node.key, ...right];
  }

  /** Return the height of the tree. */
  height(): number {
    return this._height(this.root);
  }

  private _height(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }

    const leftHeight = this._height(node.left);
    const rightHeight = this._height(node.right);
    return Math.max(leftHeight, rightHeight) + 1;
  }
}

