class TreeNode {
  value: number;
  left: TreeNode | null;
  right: TreeNode | null;

  constructor(value: number) {
    this.value = value;
    this.left = null;
    this.right = null;
  }
}

class BinarySearchTree {
  root: TreeNode | null;

  constructor() {
    this.root = null;
  }

  insert(value: number): void {
    this.root = this.insertNode(this.root, value);
  }

  insertNode(node: TreeNode | null, value: number): TreeNode | null {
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

  search(value: number): boolean {
    return this.searchNode(this.root, value);
  }

  searchNode(node: TreeNode | null, value: number): boolean {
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

  delete(value: number): void {
    this.root = this.deleteNode(this.root, value);
  }

  deleteNode(node: TreeNode | null, value: number): TreeNode | null {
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

      const minRightNode = this.findMinNode(node.right);
      node.value = minRightNode.value;
      node.right = this.deleteNode(node.right, minRightNode.value);
    }

    return node;
  }

  findMinNode(node: TreeNode | null): TreeNode {
    if (node === null || node.left === null) {
      return node;
    }
    return this.findMinNode(node.left);
  }

  inOrderTraversal(): number[] {
    const result: number[] = [];
    this.inOrderTraversalNode(this.root, result);
    return result;
  }

  inOrderTraversalNode(node: TreeNode | null, result: number[]): void {
    if (node === null) {
      return;
    }

    this.inOrderTraversalNode(node.left, result);
    result.push(node.value);
    this.inOrderTraversalNode(node.right, result);
  }

  height(): number {
    return this.heightNode(this.root);
  }

  heightNode(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }

    const leftHeight = this.heightNode(node.left);
    const rightHeight = this.heightNode(node.right);

    return Math.max(leftHeight, rightHeight) + 1;
  }
}

// Example usage:
const bst = new BinarySearchTree();
bst.insert(5);
bst.insert(3);
bst.insert(7);
bst.insert(2);
bst.insert(4);
bst.insert(6);
bst.insert(8);

console.log(bst.inOrderTraversal()); // Output: [2, 3, 4, 5, 6, 7, 8]
console.log(bst.search(4)); // Output: true
console.log(bst.search(9)); // Output: false
bst.delete(4);
console.log(bst.inOrderTraversal()); // Output: [2,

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
