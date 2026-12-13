/**
 * A simple binary search tree with insert, search, delete, inOrderTraversal, and height methods.
 */
class BinarySearchTree {
  private root: TreeNode | null = null;

  /** Insert a value into the tree. */
  insert(v: number): void {
    if (this.root === null) {
      this.root = new TreeNode(v);
    } else {
      this._insert(this.root, v);
    }
  }

  /** Search for a value in the tree. */
  search(v: number): boolean {
    return this._search(this.root, v);
  }

  /** Delete a value from the tree. */
  delete(v: number): void {
    this.root = this._delete(this.root, v);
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

  private _insert(node: TreeNode | null, v: number): void {
    if (node === null) {
      this.root = new TreeNode(v);
    } else if (v < node.value) {
      this._insert(node.left, v);
    } else if (v > node.value) {
      this._insert(node.right, v);
    } else {
      // Ignore duplicates
    }
  }

  private _search(node: TreeNode | null, v: number): boolean {
    if (node === null) {
      return false;
    } else if (v < node.value) {
      return this._search(node.left, v);
    } else if (v > node.value) {
      return this._search(node.right, v);
    } else {
      return true;
    }
  }

  private _delete(node: TreeNode | null, v: number): TreeNode | null {
    if (node === null) {
      return null;
    } else if (v < node.value) {
      node.left = this._delete(node.left, v);
    } else if (v > node.value) {
      node.right = this._delete(node.right, v);
    } else {
      if (node.left === null) {
        return node.right;
      } else if (node.right === null) {
        return node.left;
      } else {
        const successor = this._findMin(node.right);
        node.value = successor.value;
        node.right = this._delete(node.right, successor.value);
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

  private _inOrderTraversal(node: TreeNode | null, result: number[]): void {
    if (node !== null) {
      this._inOrderTraversal(node.left, result);
      result.push(node.value);
      this._inOrderTraversal(node.right, result);
    }
  }

  private _height(node: TreeNode | null): number {
    if (node === null) {
      return 0;
    }
    return Math.max(this._height(node.left), this._height(node.right)) + 1;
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


;(function(){try{
  const b=new BinarySearchTree();[5,3,7,2,4,6,8].forEach(v=>b.insert(v));
  const a=b.inOrderTraversal(),s1=b.search(4),s2=b.search(9);b.delete(4);
  const a2=b.inOrderTraversal(),h=b.height();
  const okA=Array.isArray(a)&&JSON.stringify(a)==='[2,3,4,5,6,7,8]';
  const okD=Array.isArray(a2)&&JSON.stringify(a2)==='[2,3,5,6,7,8]';
  console.log('TEST '+((okA&&s1===true&&s2===false&&okD&&h===3)?'PASS':'FAIL')+' inorder='+JSON.stringify(a)+' del4='+JSON.stringify(a2)+' h='+h);
}catch(e){console.log('TEST ERROR '+e.message);}})();
