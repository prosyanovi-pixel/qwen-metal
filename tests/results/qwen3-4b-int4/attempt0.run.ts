/** A binary search tree with numeric keys. */
class BST {
  private root: TreeNode | null = null;

  /** Insert a value into the tree. Duplicates are ignored. */
  insert(v: number): void {
    this.root = this.insertRecursive(this.root, v);
  }

  /** Search for a value in the tree. Returns true if found. */
  search(v: number): boolean {
    return this.searchRecursive(this.root, v);
  }

  /** Delete a value from the tree. */
  delete(v: number): void {
    this.root = this.deleteRecursive(this.root, v);
  }

  /** Perform an in-order traversal and return numbers in ascending order. */
  inOrderTraversal(): number[] {
    const result: number[] = [];
    this.inOrderTraversalRecursive(this.root, result);
    return result;
  }

  /** Returns the height of the tree (0 for empty). */
  height(): number {
    return this.heightRecursive(this.root);
  }

  private insertRecursive(node: TreeNode | null, v: number): TreeNode | null {
    if (node === null) {
      return new TreeNode(v);
    }
    if (v === node.key) {
      return node; // ignore duplicates
    }
    if (v < node.key) {
      node.left = this.insertRecursive(node.left, v);
    } else {
      node.right = this.insertRecursive(node.right, v);
    }
    return node;
  }

  private searchRecursive(node: TreeNode | null, v: number): boolean {
    if (node === null) {
      return false;
    }
    if (v === node.key) {
      return true;
    }
    if (v < node.key) {
      return this.searchRecursive(node.left, v);
    } else {
      return this.searchRecursive(node.right, v);
    }
  }

  private deleteRecursive(node: TreeNode | null, v: number): TreeNode | null {
    if (node === null) {
      return null;
    }
    if (v < node.key) {
      node.left = this.deleteRecursive(node.left, v);
    } else if (v > node.key) {
      node.right = this.deleteRecursive(node.right, v);
    } else {
      // Node to delete found
      if (node.left === null) {
        return node.right;
      } else if (node.right === null) {
        return node.left;
      } else {
        // Node has two children: replace with in-order successor
        const successor = this.getSuccessor(node);
        node.key = successor.key;
        node.right = this.deleteRecursive(node.right, successor.key);
      }
    }
    return node;
  }

  private getSuccessor(node: TreeNode): TreeNode {
    let current = node.right;
    while (current?.left !== null) {
      current = current.left;
    }
    return current!;
  }

  private inOrderTraversalRecursive(node: TreeNode | null, result: number[]): void {
    if (node !== null) {
      this.inOrderTraversalRecursive(node.left, result);
      result.push(node.key);
      this.inOrderTraversalRecursive(node.right, result);
    }
  }

  private heightRecursive(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }
    const leftHeight = this.heightRecursive(node.left);
    const rightHeight = this.heightRecursive(node.right);
    return 1 + Math.max(leftHeight, rightHeight);
  }
}

/** A node in the binary search tree. */
class TreeNode {
  key: number;
  left: TreeNode | null = null;
  right: TreeNode | null = null;

  constructor(key: number) {
    this.key = key;
  }
}


;(function(){
  try{
    const b = new BinarySearchTree();
    [5,3,7,2,4,6,8].forEach(function(v){ b.insert(v); });
    const arr = b.inOrderTraversal();
    const s1 = b.search(4), s2 = b.search(9);
    b.delete(4);
    const arr2 = b.inOrderTraversal();
    const h = b.height();
    const okArr = Array.isArray(arr)  && JSON.stringify(arr) ==='[2,3,4,5,6,7,8]';
    const okDel = Array.isArray(arr2) && JSON.stringify(arr2)==='[2,3,5,6,7,8]';
    console.log('TEST ' + ((okArr&&s1===true&&s2===false&&okDel&&h===3)?'PASS':'FAIL')
      + ' | inorder='+JSON.stringify(arr)+' delete4='+JSON.stringify(arr2)
      + ' height='+h+' search4='+s1+' search9='+s2);
  }catch(e){ console.log('TEST ERROR | '+e.message); }
})();
