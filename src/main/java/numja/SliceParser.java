package numja;

import numja.exceptions.InvalidSliceException;
import numja.exceptions.OutOfBoundsException;

// Reads slices such as "1:3, :, 0" and returns a view of the array.
final class SliceParser {
    private SliceParser() {}

    static ndarray slice(ndarray a, String text) {
        String[] parts = text.replaceAll("\\s", "").split(",", -1);
        if (parts.length > a.ndim()) {
            throw new OutOfBoundsException("too many indices for array: array is " + a.ndim()
                + "-dimensional, but " + parts.length + " were indexed");
        }
        ndarray result = a;
        int axis = 0; // the axis of the result that the next part belongs to
        for (String part : parts) {
            if (part.contains(":")) {
                result = range(result, axis, part);
                axis++;
            } else {
                // A single index removes its axis, so the next part uses the same axis number.
                result = result.select(axis, parseIndex(part, part));
            }
        }
        return result;
    }

    private static ndarray range(ndarray a, int axis, String part) {
        String[] nums = part.split(":", -1);
        if (nums.length > 2) {
            throw new InvalidSliceException("Slice \"" + part + "\": steps are not supported yet");
        }
        int length = a.shape[axis];
        int start = nums[0].isEmpty() ? 0 : parseIndex(nums[0], part);
        int stop = nums[1].isEmpty() ? length : parseIndex(nums[1], part);
        // Like NumPy, a range that goes past the end is cut and not an error.
        start = Math.min(start, length);
        stop = Math.min(stop, length);
        return a.range(axis, start, Math.max(0, stop - start), 1);
    }

    private static int parseIndex(String text, String part) {
        int index;
        try {
            index = Integer.parseInt(text);
        } catch (NumberFormatException e) {
            throw new InvalidSliceException("Slice \"" + part + "\": \"" + text + "\" is not a whole number");
        }
        if (index < 0) {
            throw new InvalidSliceException("Slice \"" + part + "\": negative indexes are not supported yet");
        }
        return index;
    }
}
