package numja;

import java.util.Arrays;
import java.util.stream.Collectors;
import numja.exceptions.InvalidShapeException;
import numja.exceptions.OutOfBoundsException;
import numja.exceptions.ReshapeException;

// Small calculations on shapes and strides.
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

    // How far to jump in the flat array to move by 1 along each axis.
    // Shape (2,3,4) has strides (12,4,1): the last axis is packed together.
    static int[] strides(int[] shape) {
        int[] strides = new int[shape.length];
        int step = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            strides[i] = step;
            step *= shape[i];
        }
        return strides;
    }

    // Printed like a Python tuple: (2,3) or (4,) or ()
    static String format(int[] shape) {
        if (shape.length == 1) return "(" + shape[0] + ",)";
        return Arrays.stream(shape).mapToObj(String::valueOf).collect(Collectors.joining(",", "(", ")"));
    }

    // Turns a negative axis into a normal one and checks it: -1 is the last axis.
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

    // The broadcasting rule: line the shapes up from the right. Two sizes fit
    // when they are equal or when one of them is 1. Missing axes count as 1.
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

    // Strides that make an array look like a bigger shape without copying it.
    // Stride 0 along an axis reads the same value again and again.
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

    // Calculates a size given as -1 (NumPy accepts any negative number) and checks that the number of elements stays the same.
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

    // Finds strides that show the same data with a new shape, or null if a copy is needed.
    // It matches groups of old axes with groups of new axes that hold the same number of elements,
    // for example (6,4) -> (2,3,4) matches 6 with 2*3, and 4 with 4.
    static int[] reshapeStrides(int[] shape, int[] strides, int[] newShape) {
        if (size(shape) == 0) return strides(newShape);

        // Axes of size 1 never move, so they do not matter.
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
            // The old axes of the group must be packed together, or no single stride can walk over them.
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
