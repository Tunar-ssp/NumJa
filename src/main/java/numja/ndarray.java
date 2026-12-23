package numja;

import java.util.Arrays;
import numja.exceptions.InvalidShapeException;
import numja.exceptions.OutOfBoundsException;

// An array with any number of dimensions.
//
// All values are in one flat Java array. The element at index (i, j, k) is at
//   offset + i * strides[0] + j * strides[1] + k * strides[2]
// This is why transpose, slices and most reshapes need no copy: they return a "view", a new
// ndarray with other strides over the same data. Changing a view changes the original too.
public class ndarray {
    final Object data; // double[], float[], long[], int[] or boolean[], depending on dtype
    final int[] shape;
    final int[] strides; // counted in elements, not bytes
    final int offset;
    private final DType dtype;
    private final boolean writeable;

    // A new array filled with zeros.
    ndarray(DType dtype, int... shape) {
        this(dtype.newArray(Shapes.size(shape)), dtype, shape.clone(), Shapes.strides(shape), 0, true);
    }

    // Uses an existing flat array without copying it.
    ndarray(Object data, DType dtype, int[] shape) {
        this(data, dtype, shape, Shapes.strides(shape), 0, true);
    }

    private ndarray(Object data, DType dtype, int[] shape, int[] strides, int offset, boolean writeable) {
        this.data = data;
        this.dtype = dtype;
        this.shape = shape;
        this.strides = strides;
        this.offset = offset;
        this.writeable = writeable;
    }

    private ndarray view(int[] shape, int[] strides, int offset) {
        return new ndarray(data, dtype, shape, strides, offset, writeable);
    }

    //---------------------------Information----------------------

    public int[] shape() {
        return shape.clone();
    }

    public int[] strides() {
        return strides.clone();
    }

    public int ndim() {
        return shape.length;
    }

    public int size() {
        return Shapes.size(shape);
    }

    public DType dtype() {
        return dtype;
    }

    // True if both arrays use the same memory, so changing one can change the other.
    public boolean sharesMemory(ndarray other) {
        return data == other.data;
    }

    // True if the values are packed one after another in reading order.
    boolean isContiguous() {
        int expected = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            if (shape[i] == 1) continue;
            if (strides[i] != expected) return false;
            expected *= shape[i];
        }
        return true;
    }

    //---------------------------Reading and writing the flat data----------------------
    // "position" is a place in the flat array, not an index of the ndarray.

    double readDouble(int position) {
        switch (dtype) {
            case float64: return ((double[]) data)[position];
            case float32: return ((float[]) data)[position];
            case int64: return ((long[]) data)[position];
            case int32: return ((int[]) data)[position];
            default: return ((boolean[]) data)[position] ? 1 : 0;
        }
    }

    long readLong(int position) {
        switch (dtype) {
            case float64: return (long) ((double[]) data)[position];
            case float32: return (long) ((float[]) data)[position];
            case int64: return ((long[]) data)[position];
            case int32: return ((int[]) data)[position];
            default: return ((boolean[]) data)[position] ? 1 : 0;
        }
    }

    void writeDouble(int position, double value) {
        switch (dtype) {
            case float64: ((double[]) data)[position] = value; break;
            case float32: ((float[]) data)[position] = (float) value; break;
            case int64: ((long[]) data)[position] = (long) value; break;
            case int32: ((int[]) data)[position] = (int) (long) value; break;
            default: ((boolean[]) data)[position] = value != 0;
        }
    }

    void writeLong(int position, long value) {
        switch (dtype) {
            case float64: ((double[]) data)[position] = value; break;
            case float32: ((float[]) data)[position] = value; break;
            case int64: ((long[]) data)[position] = value; break;
            case int32: ((int[]) data)[position] = (int) value; break;
            default: ((boolean[]) data)[position] = value != 0;
        }
    }

    private int position(int... index) {
        if (index.length != shape.length) {
            throw new OutOfBoundsException("array is " + shape.length + "-dimensional, but "
                + index.length + " were indexed");
        }
        int position = offset;
        for (int i = 0; i < index.length; i++) {
            position += Shapes.index(index[i], shape[i], i) * strides[i];
        }
        return position;
    }

    void checkWriteable() {
        if (!writeable) {
            throw new IllegalStateException("assignment destination is read-only (it is a broadcast view)");
        }
    }

    //---------------------------Get and set----------------------

    // One element. Negative indexes count from the end.
    public double get(int... index) {
        return readDouble(position(index));
    }

    // One element without going through double, which is only exact up to 2^53.
    public long getLong(int... index) {
        return readLong(position(index));
    }

    // The value of an array with exactly one element, for example the result of sum().
    public double item() {
        checkOneElement();
        return readDouble(offset);
    }

    public long itemLong() {
        checkOneElement();
        return readLong(offset);
    }

    private void checkOneElement() {
        if (size() != 1) {
            throw new InvalidShapeException("item() needs an array with exactly 1 element, but the shape is "
                + Shapes.format(shape));
        }
    }

    // A view, for example a.get("1:3, :").
    public ndarray get(String slice) {
        return SliceParser.slice(this, slice);
    }

    // The elements where a bool array is true: a.get(a.gt(0)).
    // With an array of whole numbers it picks those rows: a.get(np.array(2, 0)).
    public ndarray get(ndarray maskOrIndexes) {
        return Masks.get(this, maskOrIndexes);
    }

    public void set(ndarray mask, double value) {
        Masks.set(this, mask, np.full(new int[0], value));
    }

    public void set(ndarray mask, ndarray values) {
        Masks.set(this, mask, values);
    }

    public void set(int[] index, double value) {
        checkWriteable();
        writeDouble(position(index), value);
    }

    public void set(int i, double value) {
        set(new int[] {i}, value);
    }

    public void set(int i, int j, double value) {
        set(new int[] {i, j}, value);
    }

    public void set(String slice, double value) {
        get(slice).fill(value);
    }

    public void set(String slice, ndarray values) {
        get(slice).assign(values);
    }

    public void fill(double value) {
        assign(np.full(new int[0], value, dtype));
    }

    // Copies values into this array, with broadcasting.
    void assign(ndarray values) {
        checkWriteable();
        // When both share memory, writing could change values that were not read yet.
        ndarray source = (sharesMemory(values) ? values.copy() : values).broadcastTo(shape);
        int length = Loops.rowLength(shape);
        int stepIn = Loops.rowStep(source);
        int stepOut = Loops.rowStep(this);
        boolean exact = !source.dtype.isFloat();
        Loops.forEachRow(shape, p -> {
            for (int i = 0; i < length; i++) {
                int from = p[0] + i * stepIn;
                int to = p[1] + i * stepOut;
                if (exact) writeLong(to, source.readLong(from));
                else writeDouble(to, source.readDouble(from));
            }
        }, source, this);
    }

    //---------------------------Views----------------------

    // One index along an axis. That axis disappears.
    ndarray select(int axis, int index) {
        int start = Shapes.index(index, shape[axis], axis);
        int[] newShape = new int[shape.length - 1];
        int[] newStrides = new int[shape.length - 1];
        for (int i = 0; i < newShape.length; i++) {
            int from = i < axis ? i : i + 1;
            newShape[i] = shape[from];
            newStrides[i] = strides[from];
        }
        return view(newShape, newStrides, offset + start * strides[axis]);
    }

    // "count" indexes along an axis: start, start + step, start + 2 * step ...
    ndarray range(int axis, int start, int count, int step) {
        int[] newShape = shape.clone();
        int[] newStrides = strides.clone();
        newShape[axis] = count;
        newStrides[axis] = strides[axis] * step;
        return view(newShape, newStrides, count == 0 ? offset : offset + start * strides[axis]);
    }

    public ndarray broadcastTo(int... target) {
        if (Arrays.equals(shape, target)) return this;
        int[] newStrides = Shapes.broadcastStrides(shape, strides, target);
        // Many elements of this view are the same place in memory, so it is read-only like in NumPy.
        return new ndarray(data, dtype, target.clone(), newStrides, offset, false);
    }

    // Reverses the axes. This only swaps shape and strides, no value moves.
    public ndarray transpose() {
        int[] axes = new int[shape.length];
        for (int i = 0; i < axes.length; i++) {
            axes[i] = axes.length - 1 - i;
        }
        return permute(axes);
    }

    // transpose(1, 0, 2): axis i of the result is axis axes[i] of this array.
    public ndarray transpose(int... axes) {
        return axes.length == 0 && shape.length > 0 ? transpose() : permute(axes);
    }

    private ndarray permute(int[] axes) {
        if (axes.length != shape.length) {
            throw new InvalidShapeException("axes don't match array: got " + axes.length
                + " axes for a " + shape.length + "-dimensional array");
        }
        int[] newShape = new int[axes.length];
        int[] newStrides = new int[axes.length];
        boolean[] used = new boolean[axes.length];
        for (int i = 0; i < axes.length; i++) {
            int axis = Shapes.axis(axes[i], shape.length);
            if (used[axis]) throw new InvalidShapeException("repeated axis in transpose");
            used[axis] = true;
            newShape[i] = shape[axis];
            newStrides[i] = strides[axis];
        }
        return view(newShape, newStrides, offset);
    }

    public ndarray T() {
        return transpose();
    }

    public ndarray swapaxes(int axis1, int axis2) {
        int[] axes = new int[shape.length];
        for (int i = 0; i < axes.length; i++) {
            axes[i] = i;
        }
        int a = Shapes.axis(axis1, shape.length);
        int b = Shapes.axis(axis2, shape.length);
        axes[a] = b;
        axes[b] = a;
        return permute(axes);
    }

    // One size can be -1, then it is calculated. Returns a view when the memory layout allows it.
    public ndarray reshape(int... newShape) {
        int[] resolved = Shapes.resolveReshape(size(), newShape);
        int[] newStrides = Shapes.reshapeStrides(shape, strides, resolved);
        if (newStrides == null) return copy().reshape(resolved);
        return view(resolved, newStrides, offset);
    }

    //---------------------------Copies----------------------

    public ndarray copy() {
        ndarray result = new ndarray(dtype, shape);
        if (isContiguous()) {
            System.arraycopy(data, offset, result.data, 0, size());
        } else {
            result.assign(this);
        }
        return result;
    }

    // A 1-dimensional copy.
    public ndarray flatten() {
        return copy().reshape(-1);
    }

    // Always a copy, like in NumPy. Floats lose the part after the point when they become whole numbers.
    public ndarray astype(DType type) {
        if (type == dtype) return copy();
        ndarray result = new ndarray(type, shape);
        result.assign(this);
        return result;
    }

    // Like astype, but without a copy when the dtype is already right.
    ndarray cast(DType type) {
        return type == dtype ? this : astype(type);
    }

    // All values in reading order.
    public double[] toDoubleArray() {
        return (double[]) astype(DType.float64).data;
    }

    //---------------------------Results along an axis----------------------
    // Without an axis they use the whole array. Like NumPy scalars, the results keep their dtype.
    // Use item() to get a Java number.

    public ndarray sum() { return np.sum(this); }
    public ndarray sum(int axis) { return np.sum(this, axis); }
    public ndarray sum(int axis, boolean keepdims) { return np.sum(this, axis, keepdims); }

    public ndarray mean() { return np.mean(this); }
    public ndarray mean(int axis) { return np.mean(this, axis); }
    public ndarray mean(int axis, boolean keepdims) { return np.mean(this, axis, keepdims); }

    public ndarray std() { return np.std(this); }
    public ndarray std(int axis) { return np.std(this, axis); }
    public ndarray std(int axis, boolean keepdims) { return np.std(this, axis, keepdims); }

    public ndarray var() { return np.var(this); }
    public ndarray var(int axis) { return np.var(this, axis); }
    public ndarray var(int axis, boolean keepdims) { return np.var(this, axis, keepdims); }

    public ndarray max() { return np.max(this); }
    public ndarray max(int axis) { return np.max(this, axis); }
    public ndarray max(int axis, boolean keepdims) { return np.max(this, axis, keepdims); }

    public ndarray min() { return np.min(this); }
    public ndarray min(int axis) { return np.min(this, axis); }
    public ndarray min(int axis, boolean keepdims) { return np.min(this, axis, keepdims); }

    public ndarray argmax() { return np.argmax(this); }
    public ndarray argmax(int axis) { return np.argmax(this, axis); }
    public ndarray argmax(int axis, boolean keepdims) { return np.argmax(this, axis, keepdims); }

    public ndarray argmin() { return np.argmin(this); }
    public ndarray argmin(int axis) { return np.argmin(this, axis); }
    public ndarray argmin(int axis, boolean keepdims) { return np.argmin(this, axis, keepdims); }

    public ndarray any() { return np.any(this); }
    public ndarray any(int axis) { return np.any(this, axis); }
    public ndarray any(int axis, boolean keepdims) { return np.any(this, axis, keepdims); }

    public ndarray all() { return np.all(this); }
    public ndarray all(int axis) { return np.all(this, axis); }
    public ndarray all(int axis, boolean keepdims) { return np.all(this, axis, keepdims); }

    //---------------------------Bridges----------------------
    // The long versions are used for whole numbers, so an int array + 1 stays an int array.

    public ndarray add(ndarray val) { return np.add(this, val); }
    public ndarray add(double val) { return np.add(this, val); }
    public ndarray add(long val) { return np.add(this, val); }

    public ndarray subtract(ndarray val) { return np.subtract(this, val); }
    public ndarray subtract(double val) { return np.subtract(this, val); }
    public ndarray subtract(long val) { return np.subtract(this, val); }

    public ndarray multiply(ndarray val) { return np.multiply(this, val); }
    public ndarray multiply(double val) { return np.multiply(this, val); }
    public ndarray multiply(long val) { return np.multiply(this, val); }

    public ndarray divide(ndarray val) { return np.divide(this, val); }
    public ndarray divide(double val) { return np.divide(this, val); }
    public ndarray divide(long val) { return np.divide(this, val); }

    public ndarray power(ndarray val) { return np.power(this, val); }
    public ndarray power(double val) { return np.power(this, val); }
    public ndarray power(long val) { return np.power(this, val); }

    // Short names
    public ndarray sub(ndarray val) { return subtract(val); }
    public ndarray sub(double val) { return subtract(val); }
    public ndarray sub(long val) { return subtract(val); }
    public ndarray mul(ndarray val) { return multiply(val); }
    public ndarray mul(double val) { return multiply(val); }
    public ndarray mul(long val) { return multiply(val); }
    public ndarray div(ndarray val) { return divide(val); }
    public ndarray div(double val) { return divide(val); }
    public ndarray div(long val) { return divide(val); }

    // Comparisons give bool arrays
    public ndarray gt(ndarray val) { return Elementwise.compare(CompareOp.GREATER, this, val); }
    public ndarray gt(double val) { return gt(Elementwise.scalarFor(this, val)); }
    public ndarray gt(long val) { return gt(Elementwise.scalarFor(this, val)); }
    public ndarray ge(ndarray val) { return Elementwise.compare(CompareOp.GREATER_EQUAL, this, val); }
    public ndarray ge(double val) { return ge(Elementwise.scalarFor(this, val)); }
    public ndarray ge(long val) { return ge(Elementwise.scalarFor(this, val)); }
    public ndarray lt(ndarray val) { return Elementwise.compare(CompareOp.LESS, this, val); }
    public ndarray lt(double val) { return lt(Elementwise.scalarFor(this, val)); }
    public ndarray lt(long val) { return lt(Elementwise.scalarFor(this, val)); }
    public ndarray le(ndarray val) { return Elementwise.compare(CompareOp.LESS_EQUAL, this, val); }
    public ndarray le(double val) { return le(Elementwise.scalarFor(this, val)); }
    public ndarray le(long val) { return le(Elementwise.scalarFor(this, val)); }
    public ndarray eq(ndarray val) { return Elementwise.compare(CompareOp.EQUAL, this, val); }
    public ndarray eq(double val) { return eq(Elementwise.scalarFor(this, val)); }
    public ndarray eq(long val) { return eq(Elementwise.scalarFor(this, val)); }
    public ndarray ne(ndarray val) { return Elementwise.compare(CompareOp.NOT_EQUAL, this, val); }
    public ndarray ne(double val) { return ne(Elementwise.scalarFor(this, val)); }
    public ndarray ne(long val) { return ne(Elementwise.scalarFor(this, val)); }
    public ndarray and(ndarray val) { return np.logicalAnd(this, val); }
    public ndarray or(ndarray val) { return np.logicalOr(this, val); }
    public ndarray not() { return np.logicalNot(this); }

    public ndarray squeeze() { return np.squeeze(this); }
    public ndarray squeeze(int axis) { return np.squeeze(this, axis); }
    public ndarray clip(double min, double max) { return np.clip(this, min, max); }
    public ndarray clip(long min, long max) { return np.clip(this, min, max); }
    public ndarray argsort() { return np.argsort(this); }
    public ndarray argsort(int axis) { return np.argsort(this, axis); }

    public ndarray dot(ndarray other) { return np.dot(this, other); }

    //---------------------------Printing----------------------

    @Override
    public String toString() {
        return Printer.print(this);
    }
}
