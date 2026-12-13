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
  root: TreeNode | null = null;

  insert(key: number): void {
    if (this.root === null) {
      this.root = new TreeNode(key);
    } else {
      this.insertNode(this.root, key);
    }
  }

  insertNode(node: TreeNode, key: number): void {
    if (key < node.key) {
      if (node.left === null) {
        node.left = new TreeNode(key);
      } else {
        this.insertNode(node.left, key);
      }
    } else if (key > node.key) {
      if (node.right === null) {
        node.right = new TreeNode(key);
      } else {
        this.insertNode(node.right, key);
      }
    }
  }

  search(key: number): boolean {
    return this.searchNode(this.root, key);
  }

  searchNode(node: TreeNode | null, key: number): boolean {
    if (node === null) {
      return false;
    }
    if (key === node.key) {
      return true;
    }
    if (key < node.key) {
      return this.searchNode(node.left, key);
    } else {
      return this.searchNode(node.right, key);
    }
  }

  delete(key: number): void {
    this.root = this.deleteNode(this.root, key);
  }

  deleteNode(node: TreeNode | null, key: number): TreeNode | null {
    if (node === null) {
      return null;
    }
    if (key < node.key) {
      node.left = this.deleteNode(node.left, key);
    } else if (key > node.key) {
      node.right = this.deleteNode(node.right, key);
    } else {
      if (node.left === null && node.right === null) {
        node = null;
      } else if (node.left === null) {
        node = node.right;
      } else if (node.right === null) {
        node = node.left;
      } else {
        const successor = this.findMinNode(node.right);
        node.key = successor.key;
        node.right = this.deleteNode(node.right, successor.key);
      }
    }
    return node;
  }

  findMinNode(node: TreeNode): TreeNode {
    let current = node;
    while (current.left !== null) {
      current = current.left;
    }
    return current;
  }

  inOrderTraversal(): number[] {
    return this.inOrderTraversalHelper(this.root);
  }

  inOrderTraversalHelper(node: TreeNode | null): number[] {
    if (node === null) {
      return [];
    }
    return this.inOrderTraversalHelper(node.left).concat(node.key).concat(this.inOrderTraversalHelper(node.right));
  }

  height(): number {
    return this.heightHelper(this.root);
  }

  heightHelper(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }
    return Math.max(this.heightHelper(node.left), this.heightHelper(node.right)) + 1;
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
