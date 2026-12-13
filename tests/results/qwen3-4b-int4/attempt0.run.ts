/** A node in a binary search tree. */
class TreeNode {
  constructor(public key: number, public left: TreeNode | null = null, public right: TreeNode | null = null) {}
}

/** A binary search tree that stores numeric keys. */
class BinarySearchTree {
  private root: TreeNode | null = null;

  /** Insert a value into the tree. Duplicate keys are not allowed. */
  insert(v: number): void {
    this.root = this.insertRecursive(this.root, v);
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

  /** Search for a value in the tree and return true if found. */
  search(v: number): boolean {
    return this.searchRecursive(this.root, v);
  }

  private searchRecursive(node: TreeNode | null, v: number): boolean {
    if (node === null) {
      return false;
    }
    if (v === node.key) {
      return true;
    }
    return v < node.key ? this.searchRecursive(node.left, v) : this.searchRecursive(node.right, v);
  }

  /** Delete a value from the tree. */
  delete(v: number): void {
    this.root = this.deleteRecursive(this.root, v);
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

  /** Perform an in-order traversal and return the values in ascending order. */
  inOrderTraversal(): number[] {
    const result: number[] = [];
    this.inOrderTraversalRecursive(this.root, result);
    return result;
  }

  private inOrderTraversalRecursive(node: TreeNode | null, result: number[]): void {
    if (node === null) {
      return;
    }
    this.inOrderTraversalRecursive(node.left, result);
    result.push(node.key);
    this.inOrderTraversalRecursive(node.right, result);
  }

  /** Return the height of the tree (number of nodes on the longest path from root to leaf). */
  height(): number {
    return this.heightRecursive(this.root);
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
