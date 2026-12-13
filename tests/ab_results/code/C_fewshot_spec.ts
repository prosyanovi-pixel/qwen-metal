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
  private root: TreeNode | null;

  constructor() {
    this.root = null;
  }

  insert(key: number): void {
    if (this.root === null) {
      this.root = new TreeNode(key);
    } else {
      this._insert(this.root, key);
    }
  }

  private _insert(node: TreeNode, key: number): void {
    if (key < node.key) {
      if (node.left === null) {
        node.left = new TreeNode(key);
      } else {
        this._insert(node.left, key);
      }
    } else if (key > node.key) {
      if (node.right === null) {
        node.right = new TreeNode(key);
      } else {
        this._insert(node.right, key);
      }
    } else {
      // Ignore duplicate keys
    }
  }

  search(key: number): boolean {
    return this._search(this.root, key);
  }

  private _search(node: TreeNode | null, key: number): boolean {
    if (node === null) {
      return false;
    }
    if (key < node.key) {
      return this._search(node.left, key);
    } else if (key > node.key) {
      return this._search(node.right, key);
    } else {
      return true;
    }
  }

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
      if (node.left === null && node.right === null) {
        return null;
      } else if (node.left === null) {
        return node.right;
      } else if (node.right === null) {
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
    while (node.left !== null) {
      node = node.left;
    }
    return node;
  }

  inOrderTraversal(): number[] {
    const result: number[] = [];
    this._inOrderTraversal(this.root, result);
    return result;
  }

  private _inOrderTraversal(node: TreeNode | null, result: number[]): void {
    if (node === null) {
      return;
    }
    this._inOrderTraversal(node.left, result);
    result.push(node.key);
    this._inOrderTraversal(node.right, result);
  }

  height(): number {
    return this._height(this.root);
  }

  private _height(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }
    return Math.max(this._height(node.left), this._height(node.right)) + 1;
  }
}

