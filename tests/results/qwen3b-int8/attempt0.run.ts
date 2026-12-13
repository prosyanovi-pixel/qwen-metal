/**
 * A binary search tree with numeric keys.
 */
class BinarySearchTree {
  private root: TreeNode | null = null;

  /**
   * Inserts a value into the tree, ignoring duplicates.
   * @param key - The numeric key to insert.
   */
  insert(key: number): void {
    this.root = this._insert(this.root, key);
  }

  /**
   * Searches for a key in the tree and returns true if found.
   * @param key - The numeric key to search for.
   * @returns True if the key is found, false otherwise.
   */
  search(key: number): boolean {
    return this._search(this.root, key) !== null;
  }

  /**
   * Deletes a key from the tree.
   * @param key - The numeric key to delete.
   */
  delete(key: number): void {
    this.root = this._delete(this.root, key);
  }

  /**
   * Performs an in-order traversal of the tree and returns the keys in ascending order.
   * @returns An array of numbers representing the keys in ascending order.
   */
  inOrderTraversal(): number[] {
    return this._inOrderTraversal(this.root) || [];
  }

  /**
   * Returns the height of the tree.
   * @returns The number of nodes on the longest path from the root to a leaf.
   */
  height(): number {
    return this._height(this.root);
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

  private _search(node: TreeNode | null, key: number): TreeNode | null {
    if (node === null || node.key === key) {
      return node;
    }
    if (key < node.key) {
      return this._search(node.left, key);
    } else {
      return this._search(node.right, key);
    }
  }

  private _delete(node: TreeNode | null, key: number): TreeNode | null {
    if (node === null) {
      return node;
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

  private _inOrderTraversal(node: TreeNode | null): number[] {
    if (node === null) {
      return [];
    }
    const left = this._inOrderTraversal(node.left);
    const right = this._inOrderTraversal(node.right);
    return [...left, node.key, ...right];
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

/**
 * A node in the binary search tree.
 */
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
