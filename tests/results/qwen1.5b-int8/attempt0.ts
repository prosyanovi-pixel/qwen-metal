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

class BinarySearchTree {
  private root: TreeNode | null = null;

  /** Insert a value into the tree. */
  insert(key: number): void {
    if (!this.root) {
      this.root = new TreeNode(key);
      return;
    }
    this._insert(this.root, key);
  }

  /** Search for a value in the tree. */
  search(key: number): boolean {
    return this._search(this.root, key);
  }

  /** Delete a value from the tree. */
  delete(key: number): void {
    this.root = this._delete(this.root, key);
  }

  /** Perform an in-order traversal of the tree. */
  inOrderTraversal(): number[] {
    const result: number[] = [];
    this._inOrderTraversal(this.root, result);
    return result;
  }

  /** Get the height of the tree. */
  height(): number {
    return this._height(this.root);
  }

  private _insert(node: TreeNode | null, key: number): void {
    if (!node) {
      return new TreeNode(key);
    }
    if (key < node.key) {
      node.left = this._insert(node.left, key);
    } else if (key > node.key) {
      node.right = this._insert(node.right, key);
    }
  }

  private _search(node: TreeNode | null, key: number): boolean {
    if (!node) {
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

  private _delete(node: TreeNode | null, key: number): TreeNode | null {
    if (!node) {
      return null;
    }
    if (key < node.key) {
      node.left = this._delete(node.left, key);
    } else if (key > node.key) {
      node.right = this._delete(node.right, key);
    } else {
      if (!node.left) {
        return node.right;
      } else if (!node.right) {
        return node.left;
      } else {
        const successor = this._findMin(node.right);
        node.key = successor.key;
        node.right = this._delete(node.right, successor.key);
      }
    }
    return node;
  }

  private _findMin(node: TreeNode): TreeNode {
    while (node.left) {
      node = node.left;
    }
    return node;
  }

  private _inOrderTraversal(node: TreeNode | null, result: number[]): void {
    if (!node) {
      return;
    }
    this._inOrderTraversal(node.left, result);
    result.push(node.key);
    this._inOrderTraversal(node.right, result);
  }

  private _height(node: TreeNode | null): number {
    if (!node) {
      return 0;
    }
    return Math.max(this._height(node.left), this._height(node.right)) + 1;
  }
}

