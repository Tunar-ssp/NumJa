package numja;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import numja.exceptions.InvalidSliceException;
import numja.exceptions.OutOfBoundsException;

final class SliceParser {
    private SliceParser() {}

    static ndarray slice(ndarray a, String text) {
        List<String> parts = new ArrayList<>(Arrays.asList(text.replaceAll("\\s", "").split(",", -1)));
        if (parts.size() > 1 && parts.get(parts.size() - 1).isEmpty()) parts.remove(parts.size() - 1);
        expandDots(parts, a.ndim());

        if (parts.size() > a.ndim()) {
            throw new OutOfBoundsException("too many indices for array: array is " + a.ndim()
                + "-dimensional, but " + parts.size() + " were indexed");
        }
        ndarray result = a;
        int axis = 0; //the axis of the result that the next part belongs to
        for (String part : parts) {
            if (part.contains(":")) {
                result = range(result, axis, part);
                axis++;
            } else {
                //a[2] removes the axis, a[2:3] keeps it
                result = result.select(axis, parseNumber(part, part));
            }
        }
        return result;
    }

    private static void expandDots(List<String> parts, int ndim) {
        int dots = parts.indexOf("...");
        if (dots < 0) return;
        if (dots != parts.lastIndexOf("...")) {
            throw new InvalidSliceException("an index can only have a single ellipsis ('...')");
        }
        parts.remove(dots);
        parts.addAll(dots, Collections.nCopies(Math.max(0, ndim - parts.size()), ":"));
    }

    //start:stop:step, all of them are optional
    private static ndarray range(ndarray a, int axis, String part) {
        String[] nums = part.split(":", -1);
        if (nums.length > 3) throw new InvalidSliceException("Slice \"" + part + "\" has too many ':'");

        int length = a.shape[axis];
        int step = nums.length < 3 || nums[2].isEmpty() ? 1 : parseNumber(nums[2], part);
        if (step == 0) throw new InvalidSliceException("slice step cannot be zero");

        int lowest = step > 0 ? 0 : -1;
        int highest = step > 0 ? length : length - 1;
        int start = nums[0].isEmpty() ? (step > 0 ? lowest : highest) : limit(parseNumber(nums[0], part), length, lowest, highest);
        int stop = nums[1].isEmpty() ? (step > 0 ? highest : lowest) : limit(parseNumber(nums[1], part), length, lowest, highest);

        long distance = step > 0 ? (long) stop - start : (long) start - stop;
        long stepSize = Math.abs((long) step);
        int count = distance <= 0 ? 0 : (int) ((distance + stepSize - 1) / stepSize);
        return a.range(axis, start, count, count <= 1 ? 1 : step);
    }

    private static int limit(int index, int length, int lowest, int highest) {
        if (index < 0) index += length;
        return Math.max(lowest, Math.min(index, highest));
    }

    private static int parseNumber(String text, String part) {
        try {
            return Integer.parseInt(text);
        } catch (NumberFormatException e) {
            throw new InvalidSliceException("Slice \"" + part + "\": \"" + text + "\" is not a whole number");
        }
    }
}
