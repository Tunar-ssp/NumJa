package numja;

import java.util.Arrays;
import numja.exceptions.InvalidDTypeException;
import numja.exceptions.InvalidShapeException;
import numja.exceptions.OutOfBoundsException;

// Indexing with arrays: a.get(mask), a.set(mask, values), a.get(indexes) and np.where.
final class Masks {
    private Masks() {}

    static ndarray get(ndarray a, ndarray index) {
        if (index.dtype().isInteger()) return take(a, index);

        int[] shape = selectedShape(a, index);
        ndarray out = new ndarray(a.dtype(), shape);
        int[] next = {0};
        forEachSelected(a, index, position -> copyValue(a, position, out, next[0]++));
        return out;
    }

    static void set(ndarray a, ndarray mask, ndarray values) {
        a.checkWriteable();
        // copy() packs the values in the same order in which the selected places are visited.
        ndarray source = values.broadcastTo(selectedShape(a, mask)).copy();
        int[] next = {0};
        forEachSelected(a, mask, position -> copyValue(source, next[0]++, a, position));
    }

    private interface PositionAction {
        void run(int position);
    }

    // The mask can have fewer axes than the array. Then it selects whole rows (or bigger blocks).
    private static int[] selectedShape(ndarray a, ndarray mask) {
        if (mask.dtype() != DType.bool) {
            throw new InvalidDTypeException("a mask must be a bool array, but it is " + mask.dtype());
        }
        if (mask.ndim() > a.ndim() || !Arrays.equals(mask.shape, Arrays.copyOf(a.shape, mask.ndim()))) {
            throw new InvalidShapeException("a mask of shape " + Shapes.format(mask.shape)
                + " does not fit an array of shape " + Shapes.format(a.shape));
        }
        int[] rest = Arrays.copyOfRange(a.shape, mask.ndim(), a.ndim());
        int[] shape = new int[rest.length + 1];
        shape[0] = (int) np.sum(mask).itemLong();
        System.arraycopy(rest, 0, shape, 1, rest.length);
        return shape;
    }

    private static void forEachSelected(ndarray a, ndarray mask, PositionAction action) {
        // Give the mask the same shape as the array: (2,) becomes (2,1,1) and then (2,3,4).
        int[] ones = Arrays.copyOf(mask.shape, a.ndim());
        Arrays.fill(ones, mask.ndim(), a.ndim(), 1);
        ndarray full = mask.reshape(ones).broadcastTo(a.shape);
        int length = Loops.rowLength(a.shape);
        int stepA = Loops.rowStep(a);
        int stepMask = Loops.rowStep(full);
        boolean[] selected = (boolean[]) full.data;
        Loops.forEachRow(a.shape, p -> {
            for (int i = 0; i < length; i++) {
                if (selected[p[1] + i * stepMask]) action.run(p[0] + i * stepA);
            }
        }, a, full);
    }

    private static void copyValue(ndarray from, int fromPosition, ndarray to, int toPosition) {
        if (from.dtype().isFloat()) to.writeDouble(toPosition, from.readDouble(fromPosition));
        else to.writeLong(toPosition, from.readLong(fromPosition));
    }

    // a.get(np.array(2, 0, 0)): rows 2, 0 and 0.
    private static ndarray take(ndarray a, ndarray indexes) {
        if (a.ndim() == 0) throw new OutOfBoundsException("too many indices for array: array is 0-dimensional");
        int[] rest = Arrays.copyOfRange(a.shape, 1, a.ndim());
        int[] shape = Arrays.copyOf(indexes.shape, indexes.ndim() + rest.length);
        System.arraycopy(rest, 0, shape, indexes.ndim(), rest.length);

        int blockSize = Shapes.size(rest);
        ndarray out = new ndarray(a.dtype(), shape);
        ndarray packed = a.isContiguous() ? a : a.copy();
        long[] rows = (long[]) indexes.astype(DType.int64).data;
        for (int i = 0; i < rows.length; i++) {
            int row = Shapes.index(Math.toIntExact(rows[i]), a.shape[0], 0);
            System.arraycopy(packed.data, packed.offset + row * blockSize, out.data, i * blockSize, blockSize);
        }
        return out;
    }

    static ndarray where(ndarray condition, ndarray x, ndarray y) {
        DType type = DType.promote(x.dtype(), y.dtype());
        int[] shape = Shapes.broadcast(condition.shape, Shapes.broadcast(x.shape, y.shape));
        ndarray c = condition.cast(DType.bool).broadcastTo(shape);
        ndarray a = x.cast(type).broadcastTo(shape);
        ndarray b = y.cast(type).broadcastTo(shape);
        ndarray out = new ndarray(type, shape);
        boolean[] choose = (boolean[]) c.data;
        int length = Loops.rowLength(shape);
        int stepC = Loops.rowStep(c);
        int stepA = Loops.rowStep(a);
        int stepB = Loops.rowStep(b);
        Loops.forEachRow(shape, p -> {
            for (int i = 0; i < length; i++) {
                if (choose[p[0] + i * stepC]) copyValue(a, p[1] + i * stepA, out, p[3] + i);
                else copyValue(b, p[2] + i * stepB, out, p[3] + i);
            }
        }, c, a, b, out);
        return out;
    }
}
