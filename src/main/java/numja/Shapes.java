package numja;

import java.util.Arrays;
import java.util.stream.Collectors;
import numja.exceptions.InvalidShapeException;
import numja.exceptions.OutOfBoundsException;
import numja.exceptions.ReshapeException;

final class Shapes {
    private Shapes() {}

    static int size(int[] shape) {
        long size = 1;
        for (int n : shape) {
            if (n < 0) throw new InvalidShapeException("negative dimensions are not allowed: " + format(shape));
            size *= n;
            if (size > Integer.MAX_VALUE) {
                throw new InvalidShapeException("array is too big: " + format(shape));
            }
        }
        return (int) size;
    }

    //Shape (2,3,4) -> strides (12,4,1)
    static int[] strides(int[] shape) {
        int[] strides = new int[shape.length];
        int step = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            strides[i] = step;
            step *= shape[i];
        }
        return strides;
    }

    static String format(int[] shape) {
        if (shape.length == 1) return "(" + shape[0] + ",)";
        return Arrays.stream(shape).mapToObj(String::valueOf).collect(Collectors.joining(",", "(", ")"));
    }

    static int axis(int axis, int ndim) {
        if (axis < -ndim || axis >= ndim) {
            throw new OutOfBoundsException("axis " + axis + " is out of bounds for array of dimension " + ndim);
        }
        return axis < 0 ? axis + ndim : axis;
    }

    static int index(int index, int length, int axis) {
        if (index < -length || index >= length) {
            throw new OutOfBoundsException("index " + index + " is out of bounds for axis " + axis + " with size " + length);
        }
        return index < 0 ? index + length : index;
    }

    //Broadcasting: compare shapes from the right, sizes must be equal or one of them 1
    static int[] broadcast(int[] a, int[] b) {
        int ndim = Math.max(a.length, b.length);
        int[] result = new int[ndim];
        for (int i = 1; i <= ndim; i++) {
            int sizeA = i <= a.length ? a[a.length - i] : 1;
            int sizeB = i <= b.length ? b[b.length - i] : 1;
            if (sizeA != sizeB && sizeA != 1 && sizeB != 1) {
                throw new InvalidShapeException("operands could not be broadcast together with shapes "
                    + format(a) + " " + format(b));
            }
            result[ndim - i] = sizeA == 1 ? sizeB : sizeA;
        }
        return result;
    }

    //Stride 0 means: read the same value again and again. No copy needed
    static int[] broadcastStrides(int[] shape, int[] strides, int[] target) {
        int extra = target.length - shape.length;
        boolean fits = extra >= 0;
        int[] result = new int[target.length];
        for (int i = 0; i < shape.length && fits; i++) {
            if (shape[i] == target[extra + i]) {
                result[extra + i] = strides[i];
            } else if (shape[i] != 1) {
                fits = false;
            }
        }
        if (!fits) {
            throw new InvalidShapeException("could not broadcast array from shape " + format(shape)
                + " into shape " + format(target));
        }
        return result;
    }

    static int[] resolveReshape(int size, int[] requested) {
        int[] shape = requested.clone();
        int unknown = -1;
        long known = 1;
        for (int i = 0; i < shape.length; i++) {
            if (shape[i] < 0) {
                if (unknown >= 0) throw new ReshapeException("can only specify one unknown dimension");
                unknown = i;
            } else {
                known *= shape[i];
            }
        }
        if (unknown >= 0 && known > 0 && size % known == 0) {
            shape[unknown] = (int) (size / known);
            known = size;
        } else if (unknown >= 0) {
            known = -1;
        }
        if (known != size) {
            throw new ReshapeException("cannot reshape array of size " + size + " into shape " + format(requested));
        }
        return shape;
    }

    //Returns null if this reshape is not possible without a copy
    //(6,4) -> (2,3,4): 6 is matched with 2*3 and 4 with 4
    static int[] reshapeStrides(int[] shape, int[] strides, int[] newShape) {
        if (size(shape) == 0) return strides(newShape);

        int[] keep = java.util.stream.IntStream.range(0, shape.length).filter(i -> shape[i] != 1).toArray();
        int[] oldShape = Arrays.stream(keep).map(i -> shape[i]).toArray();
        int[] oldStrides = Arrays.stream(keep).map(i -> strides[i]).toArray();

        int[] result = new int[newShape.length];
        int oldStart = 0;
        int newStart = 0;
        while (oldStart < oldShape.length && newStart < newShape.length) {
            int oldEnd = oldStart + 1;
            int newEnd = newStart + 1;
            int oldCount = oldShape[oldStart];
            int newCount = newShape[newStart];
            while (oldCount != newCount) {
                if (newCount < oldCount) newCount *= newShape[newEnd++];
                else oldCount *= oldShape[oldEnd++];
            }
            for (int i = oldStart; i < oldEnd - 1; i++) {
                if (oldStrides[i] != oldShape[i + 1] * oldStrides[i + 1]) return null;
            }
            int step = oldStrides[oldEnd - 1];
            for (int i = newEnd - 1; i >= newStart; i--) {
                result[i] = step;
                step *= newShape[i];
            }
            oldStart = oldEnd;
            newStart = newEnd;
        }
        return result;
    }
}
