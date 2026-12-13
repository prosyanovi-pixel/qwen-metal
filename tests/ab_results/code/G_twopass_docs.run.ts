```ts
/**
 * A binary search tree implementation in TypeScript.
 */
class TreeNode {
  /**
   * The key of the node.
   */
  key: number;

  /**
   * The left child of the node.
   */
  left: TreeNode | null;

  /**
   * The right child of the node.
   */
  right: TreeNode | null;

  /**
   * Constructor for the TreeNode class.
   * @param key The key of the node.
   */
  constructor(key: number) {
    this.key = key;
    this.left = null;
    this.right = null;
  }
}

/**
 * A binary search tree implementation in TypeScript.
 */
class BinarySearchTree {
  /**
   * The root of the binary search tree.
   */
  private root: TreeNode | null;

  /**
   * Constructor for the BinarySearchTree class.
   */
  constructor() {
    this.root = null;
  }

  /**
   * Inserts a new key into the binary search tree.
   * @param key The key to insert.
   */
  insert(key: number): void {
    if (this.root === null) {
      this.root = new TreeNode(key);
    } else {
      this._insert(this.root, key);
    }
  }

  /**
   * Private method to insert a new key into the binary search tree.
   * @param node The current node being processed.
   * @param key The key to insert.
   */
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
    }
  }

  /**
   * Searches for a key in the binary search tree.
   * @param key The key to search for.
   * @returns true if the key is found, false otherwise.
   */
  search(key: number): boolean {
    return this._search(this.root, key);
  }

  /**
   * Private method to search for a key in the binary search tree.
   * @param node The current node being processed.
   * @param key The key to search for.
   * @returns true if the key is found, false otherwise.
   */
  private _search(node: TreeNode | null, key: number): boolean {
    if (node === null) {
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

  /**
   * Deletes a key from the binary search tree.
   * @param key The key to delete.
   */
  delete(key: number): void {
    this.root = this._delete(this.root, key);
  }

  /**
   * Private method to delete a key from the binary search tree.
   * @param node The current node being processed.
   * @param key The key to delete.
   * @returns The new root of the tree after deletion.
   */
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

  /**
   * Finds the minimum key in the binary search tree.
   * @returns The minimum key in the tree.
   */
  _findMin

;(function(){try{
  const b=new BinarySearchTree();[5,3,7,2,4,6,8].forEach(v=>b.insert(v));
  const a=b.inOrderTraversal(),s1=b.search(4),s2=b.search(9);b.delete(4);
  const a2=b.inOrderTraversal(),h=b.height();
  const okA=Array.isArray(a)&&JSON.stringify(a)==='[2,3,4,5,6,7,8]';
  const okD=Array.isArray(a2)&&JSON.stringify(a2)==='[2,3,5,6,7,8]';
  console.log('TEST '+((okA&&s1===true&&s2===false&&okD&&h===3)?'PASS':'FAIL')+' inorder='+JSON.stringify(a)+' del4='+JSON.stringify(a2)+' h='+h);
}catch(e){console.log('TEST ERROR '+e.message);}})();
