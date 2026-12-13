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

  /** Insert a value into the tree. */
  insert(key: number): void {
    this.root = this._insertRecursive(this.root, key);
  }

  private _insertRecursive(node: TreeNode | null, key: number): TreeNode {
    if (node === null) {
      return new TreeNode(key);
    }
    if (key < node.key) {
      node.left = this._insertRecursive(node.left, key);
    } else if (key > node.key) {
      node.right = this._insertRecursive(node.right, key);
    }
    return node;
  }

  /** Search for a value in the tree. */
  search(key: number): boolean {
    return this._searchRecursive(this.root, key);
  }

  private _searchRecursive(node: TreeNode | null, key: number): boolean {
    if (node === null) {
      return false;
    }
    if (key === node.key) {
      return true;
    }
    if (key < node.key) {
      return this._searchRecursive(node.left, key);
    }
    return this._searchRecursive(node.right, key);
  }

  /** Delete a value from the tree. */
  delete(key: number): void {
    this.root = this._deleteRecursive(this.root, key);
  }

  private _deleteRecursive(node: TreeNode | null, key: number): TreeNode | null {
    if (node === null) {
      return null;
    }
    if (key < node.key) {
      node.left = this._deleteRecursive(node.left, key);
    } else if (key > node.key) {
      node.right = this._deleteRecursive(node.right, key);
    } else {
      if (node.left === null) {
        return node.right;
      } else if (node.right === null) {
        return node.left;
      }
      const successor = this._findMin(node.right);
      node.key = successor.key;
      node.right = this._deleteRecursive(node.right, successor.key);
    }
    return node;
  }

  private _findMin(node: TreeNode): TreeNode {
    while (node.left !== null) {
      node = node.left;
    }
    return node;
  }

  /** Perform an in-order traversal of the tree and return the keys in ascending order. */
  inOrderTraversal(): number[] {
    const result: number[] = [];
    this._inOrderTraversalRecursive(this.root, result);
    return result;
  }

  private _inOrderTraversalRecursive(node: TreeNode | null, result: number[]): void {
    if (node !== null) {
      this._inOrderTraversalRecursive(node.left, result);
      result.push(node.key);
      this._inOrderTraversalRecursive(node.right, result);
    }
  }

  /** Return the height of the tree. */
  height(): number {
    return this._heightRecursive(this.root);
  }

  private _heightRecursive(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }
    const leftHeight = this._heightRecursive(node.left);
    const rightHeight = this._heightRecursive(node.right);
    return Math.max(leftHeight, rightHeight) + 1;
  }
}

