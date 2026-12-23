package numja;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.List;

// Turns arrays into text that looks like NumPy's: aligned columns, and "..." in big arrays.
final class Printer {
    private static final int PRECISION = 8;     // most digits after the point
    private static final int THRESHOLD = 1000;  // arrays with more elements are shortened
    private static final int EDGE_ITEMS = 3;    // what stays at each end of a shortened axis
    private static final int LINE_WIDTH = 75;

    private final ndarray a;
    private final boolean shorten;

    // How to write the numbers. All of these are chosen so that the columns line up.
    private boolean exponent;
    private int digitsAfterPoint;
    private int left;  // characters before the point
    private int width; // characters of a whole number or bool

    private Printer(ndarray a) {
        this.a = a;
        this.shorten = a.size() > THRESHOLD;
    }

    static String print(ndarray a) {
        if (a.size() == 0) return "[]";
        if (a.ndim() == 0) return printScalar(a);
        Printer printer = new Printer(a);
        printer.chooseFormat();
        return printer.block(a, " ", LINE_WIDTH);
    }

    private static String printScalar(ndarray a) {
        if (a.dtype() == DType.bool) return a.itemLong() == 1 ? "True" : "False";
        if (!a.dtype().isFloat()) return "" + a.itemLong();
        double value = a.item();
        if (Double.isNaN(value) || Double.isInfinite(value)) return special(value);
        double size = Math.abs(value);
        BigDecimal exact = shortest(value, a.dtype());
        if (size != 0 && (size < 1e-4 || size >= 1e16)) {
            String text = scientific(value, exact, exact.stripTrailingZeros().precision() - 1);
            return text.replace(".e", "e");
        }
        String text = sign(value) + fixed(exact.abs(), 400);
        return text.endsWith(".") ? text + "0" : text;
    }

    //---------------------------Layout----------------------

    // One axis per call: the last axis becomes a line, the others put lines under each other.
    private String block(ndarray part, String indent, int lineWidth) {
        int length = part.shape[0];
        boolean cut = shorten && length > 2 * EDGE_ITEMS;
        StringBuilder text = new StringBuilder();
        StringBuilder line = new StringBuilder(indent);
        String separator = "\n".repeat(part.ndim() - 1);

        for (int i = 0; i < length; i++) {
            boolean dots = cut && i == EDGE_ITEMS;
            if (dots) i = length - EDGE_ITEMS - 1; // continue with the last items after this one
            if (part.ndim() == 1) {
                String word = dots ? "..." : number(part, part.offset + i * part.strides[0]);
                if (line.length() + word.length() > lineWidth - 1 && line.length() > indent.length()) {
                    text.append(line.toString().stripTrailing()).append("\n");
                    line = new StringBuilder(indent);
                }
                line.append(word);
                if (i < length - 1) line.append(" ");
            } else {
                text.append(indent).append(dots ? "..." : block(part.select(0, i), indent + " ", lineWidth - 1));
                if (i < length - 1) text.append(separator);
            }
        }
        if (part.ndim() == 1) text.append(line);
        return "[" + text.substring(indent.length()) + "]";
    }

    // The positions of the values that will be printed. Only these decide the column width.
    private void collect(ndarray part, List<Integer> positions) {
        if (part.ndim() == 0) {
            positions.add(part.offset);
            return;
        }
        int length = part.shape[0];
        boolean cut = shorten && length > 2 * EDGE_ITEMS;
        for (int i = 0; i < length; i++) {
            if (cut && i == EDGE_ITEMS) i = length - EDGE_ITEMS;
            collect(part.select(0, i), positions);
        }
    }

    //---------------------------Numbers----------------------

    private void chooseFormat() {
        List<Integer> positions = new ArrayList<>();
        collect(a, positions);

        if (!a.dtype().isFloat()) {
            width = a.dtype() == DType.bool ? 5 : 0;
            for (int p : positions) {
                if (a.dtype() != DType.bool) width = Math.max(width, ("" + a.readLong(p)).length());
            }
            return;
        }

        double largest = 0;
        double smallest = Double.POSITIVE_INFINITY; // smallest value that is not 0
        for (int p : positions) {
            double size = Math.abs(a.readDouble(p));
            if (size == 0 || Double.isNaN(size) || Double.isInfinite(size)) continue;
            largest = Math.max(largest, size);
            smallest = Math.min(smallest, size);
        }
        // Very big, very small or very different numbers are easier to read as 1.5e+10.
        exponent = largest != 0 && (largest >= 1e8 || smallest < 1e-4 || largest / smallest > 1000);

        for (int p : positions) {
            double value = a.readDouble(p);
            if (Double.isNaN(value) || Double.isInfinite(value)) continue;
            BigDecimal exact = shortest(value, a.dtype());
            int digits;
            if (exponent) {
                digits = Math.min(PRECISION, round(exact, PRECISION + 1).precision() - 1);
                left = Math.max(left, sign(value).length() + 1);
            } else {
                String text = fixed(exact.abs(), PRECISION);
                digits = text.length() - text.indexOf('.') - 1;
                left = Math.max(left, sign(value).length() + text.indexOf('.'));
            }
            digitsAfterPoint = Math.max(digitsAfterPoint, digits);
        }
        for (int p : positions) {
            double value = a.readDouble(p);
            if (Double.isNaN(value) || Double.isInfinite(value)) {
                left = Math.max(left, special(value).length() - rightWidth(positions) - 1);
            }
        }
        width = left + 1 + rightWidth(positions);
    }

    // Characters after the point: the digits, and for exponents also "e+10".
    private int rightWidth(List<Integer> positions) {
        if (!exponent) return digitsAfterPoint;
        int longest = 0;
        for (int p : positions) {
            double value = a.readDouble(p);
            if (Double.isNaN(value) || Double.isInfinite(value)) continue;
            String text = scientific(value, shortest(value, a.dtype()), digitsAfterPoint);
            longest = Math.max(longest, text.length() - text.indexOf('.') - 1);
        }
        return longest;
    }

    private String number(ndarray part, int position) {
        String text;
        if (part.dtype() == DType.bool) {
            text = part.readLong(position) == 1 ? "True" : "False";
        } else if (!part.dtype().isFloat()) {
            text = "" + part.readLong(position);
        } else {
            double value = part.readDouble(position);
            if (Double.isNaN(value) || Double.isInfinite(value)) {
                text = special(value);
            } else if (exponent) {
                text = scientific(value, shortest(value, part.dtype()), digitsAfterPoint);
            } else {
                text = sign(value) + fixed(shortest(value, part.dtype()).abs(), PRECISION);
                // Spaces on the right keep the points under each other.
                text += " ".repeat(digitsAfterPoint - (text.length() - text.indexOf('.') - 1));
            }
        }
        return " ".repeat(Math.max(0, width - text.length())) + text;
    }

    private static String special(double value) {
        return Double.isNaN(value) ? "nan" : value > 0 ? "inf" : "-inf";
    }

    // "-0.0" also has a sign.
    private static String sign(double value) {
        return value < 0 || 1 / value < 0 ? "-" : "";
    }

    // The shortest decimal number that still means exactly this value, for example 0.1.
    private static BigDecimal shortest(double value, DType type) {
        return new BigDecimal(type == DType.float32 ? Float.toString((float) value) : Double.toString(value));
    }

    private static BigDecimal round(BigDecimal value, int digits) {
        BigDecimal rounded = value.round(new java.math.MathContext(digits, RoundingMode.HALF_EVEN));
        return rounded.signum() == 0 ? BigDecimal.ZERO : rounded.stripTrailingZeros();
    }

    // 2.50 -> "2.5" and 3.0 -> "3."
    private static String fixed(BigDecimal value, int digits) {
        String text = value.setScale(Math.min(digits, Math.max(0, value.scale())), RoundingMode.HALF_EVEN).toPlainString();
        if (!text.contains(".")) return text + ".";
        return text.replaceAll("0+$", "");
    }

    // 12345 with 2 digits -> "1.23e+04"
    private static String scientific(double value, BigDecimal exact, int digits) {
        BigDecimal rounded = round(exact.abs(), digits + 1);
        int power = rounded.signum() == 0 ? 0 : rounded.precision() - rounded.scale() - 1;
        String text = rounded.unscaledValue().toString();
        text += "0".repeat(Math.max(0, digits + 1 - text.length()));
        return sign(value) + text.charAt(0) + "." + text.substring(1)
            + (power < 0 ? "e-" : "e+") + (Math.abs(power) < 10 ? "0" : "") + Math.abs(power);
    }
}
