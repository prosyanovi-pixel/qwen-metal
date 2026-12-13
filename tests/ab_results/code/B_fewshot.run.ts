class BinarySearchTree {
  private root: TreeNode | null = null;

  /** Insert a value into the tree. */
  insert(value: number): void {
    this.root = this.insertNode(this.root, value);
  }

  /** Search for a value in the tree. */
  search(value: number): boolean {
    return this.searchNode(this.root, value);
  }

  /** Delete a value from the tree. */
  delete(value: number): void {
    this.root = this.deleteNode(this.root, value);
  }

  /** Perform an in-order traversal of the tree. */
  inOrderTraversal(callback: (value: number) => void): void {
    this.inOrderTraversalNode(this.root, callback);
  }

  /** Get the height of the tree. */
  height(): number {
    return this.heightNode(this.root);
  }

  private insertNode(node: TreeNode | null, value: number): TreeNode | null {
    if (node === null) {
      return new TreeNode(value);
    }
    if (value < node.value) {
      node.left = this.insertNode(node.left, value);
    } else if (value > node.value) {
      node.right = this.insertNode(node.right, value);
    }
    return node;
  }

  private searchNode(node: TreeNode | null, value: number): boolean {
    if (node === null) {
      return false;
    }
    if (value === node.value) {
      return true;
    }
    if (value < node.value) {
      return this.searchNode(node.left, value);
    } else {
      return this.searchNode(node.right, value);
    }
  }

  private deleteNode(node: TreeNode | null, value: number): TreeNode | null {
    if (node === null) {
      return null;
    }
    if (value < node.value) {
      node.left = this.deleteNode(node.left, value);
    } else if (value > node.value) {
      node.right = this.deleteNode(node.right, value);
    } else {
      if (node.left === null) {
        return node.right;
      } else if (node.right === null) {
        return node.left;
      }
      const minRight = this.findMin(node.right);
      node.value = minRight.value;
      node.right = this.deleteNode(node.right, minRight.value);
    }
    return node;
  }

  private inOrderTraversalNode(node: TreeNode | null, callback: (value: number) => void): void {
    if (node !== null) {
      this.inOrderTraversalNode(node.left, callback);
      callback(node.value);
      this.inOrderTraversalNode(node.right, callback);
    }
  }

  private heightNode(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }
    const leftHeight = this.heightNode(node.left);
    const rightHeight = this.heightNode(node.right);
    return Math.max(leftHeight, rightHeight) + 1;
  }

  private findMin(node: TreeNode): TreeNode {
    while (node.left !== null) {
      node = node.left;
    }
    return node;
  }
}

class TreeNode {
  value: number;
  left: TreeNode | null = null;
  right: TreeNode | null = null;

  constructor(value: number) {
    this.value = value;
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
