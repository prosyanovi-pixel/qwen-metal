class TreeNode {
  key: number;
  left: TreeNode | null = null;
  right: TreeNode | null = null;
  constructor(key: number) {
    this.key = key;
  }
}

class BinarySearchTree {
  root: TreeNode | null = null;

  insert(key: number): void {
    if (!this.root) {
      this.root = new TreeNode(key);
    } else {
      this.insertRecursive(this.root, key);
    }
  }

  insertRecursive(node: TreeNode, key: number): void {
    if (key < node.key) {
      if (!node.left) {
        node.left = new TreeNode(key);
      } else {
        this.insertRecursive(node.left, key);
      }
    } else if (key > node.key) {
      if (!node.right) {
        node.right = new TreeNode(key);
      } else {
        this.insertRecursive(node.right, key);
      }
    }
  }

  search(key: number): boolean {
    return this.searchRecursive(this.root, key);
  }

  searchRecursive(node: TreeNode | null, key: number): boolean {
    if (!node) {
      return false;
    }
    if (node.key === key) {
      return true;
    }
    if (key < node.key) {
      return this.searchRecursive(node.left, key);
    } else {
      return this.searchRecursive(node.right, key);
    }
  }

  delete(key: number): void {
    this.root = this.deleteRecursive(this.root, key);
  }

  deleteRecursive(node: TreeNode | null, key: number): TreeNode | null {
    if (!node) {
      return null;
    }
    if (key < node.key) {
      node.left = this.deleteRecursive(node.left, key);
    } else if (key > node.key) {
      node.right = this.deleteRecursive(node.right, key);
    } else {
      if (!node.left) {
        return node.right;
      } else if (!node.right) {
        return node.left;
      } else {
        const successor = this.findMin(node.right);
        node.key = successor.key;
        node.right = this.deleteRecursive(node.right, successor.key);
      }
    }
    return node;
  }

  findMin(node: TreeNode): TreeNode {
    while (node.left) {
      node = node.left;
    }
    return node;
  }

  inOrderTraversal(): number[] {
    return this.inOrderTraversalRecursive(this.root);
  }

  inOrderTraversalRecursive(node: TreeNode | null): number[] {
    if (!node) {
      return [];
    }
    return [
      ...this.inOrderTraversalRecursive(node.left),
      node.key,
      ...this.inOrderTraversalRecursive(node.right)
    ];
  }

  height(): number {
    return this.heightRecursive(this.root);
  }

  heightRecursive(node: TreeNode | null): number {
    if (!node) {
      return 0;
    }
    return Math.max(this.heightRecursive(node.left), this.heightRecursive(node.right)) + 1;
  }
}

