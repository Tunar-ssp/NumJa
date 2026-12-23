package numja;

// Walks over one or more arrays of the same shape at the same time.
final class Loops {
    private Loops() {}

    // positions[k] is where the current row starts in the flat data of array k.
    interface RowAction {
        void run(int[] positions);
    }

    // Calls the action once per row (a row is the last axis). The action loops over the row itself,
    // so the busy inner loop stays simple and fast.
    static void forEachRow(int[] shape, RowAction action, ndarray... arrays) {
        if (Shapes.size(shape) == 0) return;

        int[] positions = new int[arrays.length];
        for (int k = 0; k < arrays.length; k++) {
            positions[k] = arrays[k].offset;
        }

        // Counts like a car's mileage counter: when one axis is full, reset it and move the axis before it.
        int[] counter = new int[shape.length];
        while (true) {
            action.run(positions);

            int axis = shape.length - 2;
            while (axis >= 0) {
                counter[axis]++;
                for (int k = 0; k < arrays.length; k++) {
                    positions[k] += arrays[k].strides[axis];
                }
                if (counter[axis] < shape[axis]) break;

                for (int k = 0; k < arrays.length; k++) {
                    positions[k] -= arrays[k].strides[axis] * shape[axis];
                }
                counter[axis] = 0;
                axis--;
            }
            if (axis < 0) return;
        }
    }

    static int rowLength(int[] shape) {
        return shape.length == 0 ? 1 : shape[shape.length - 1];
    }

    // The stride inside a row.
    static int rowStep(ndarray a) {
        return a.strides.length == 0 ? 0 : a.strides[a.strides.length - 1];
    }
}
