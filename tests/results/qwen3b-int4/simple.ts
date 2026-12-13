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
        this.root = this._insert(this.root, value);
    }

    private _insert(node: TreeNode | null, value: number): TreeNode {
        if (node === null) {
            return new TreeNode(value);
        }

        if (value < node.value) {
            node.left = this._insert(node.left, value);
        } else {
            node.right = this._insert(node.right, value);
        }

        return node;
    }

    search(value: number): boolean {
        return this._search(this.root, value);
    }

    private _search(node: TreeNode | null, value: number): boolean {
        if (node === null) {
            return false;
        }

        if (value === node.value) {
            return true;
        }

        if (value < node.value) {
            return this._search(node.left, value);
        } else {
            return this._search(node.right, value);
        }
    }

    delete(value: number): void {
        this.root = this._delete(this.root, value);
    }

    private _delete(node: TreeNode | null, value: number): TreeNode | null {
        if (node === null) {
            return null;
        }

        if (value < node.value) {
            node.left = this._delete(node.left, value);
        } else if (value > node.value) {
            node.right = this._delete(node.right, value);
        } else {
            if (node.left === null) {
                return node.right;
            }

            if (node.right === null) {
                return node.left;
            }

            const successor = this._findMin(node.right);
            node.value = successor.value;
            node.right = this._delete(node.right, successor.value);
        }

        return node;
    }

    private _findMin(node: TreeNode): TreeNode {
        while (node.left !== null) base {
            node = node.left;
        }
        return node;
    }

    inOrderTraversal(): number[] {
        return this._inOrderOrder

