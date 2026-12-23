package numja;

import java.util.function.DoubleBinaryOperator;
import java.util.function.LongBinaryOperator;

// Operations on two values. Floats use the first function, whole numbers and bools the second.
enum BinaryOp {
    ADD((x, y) -> x + y, (x, y) -> x + y),
    SUBTRACT((x, y) -> x - y, (x, y) -> x - y),
    MULTIPLY((x, y) -> x * y, (x, y) -> x * y),
    DIVIDE((x, y) -> x / y, null), // whole numbers are turned into floats before a division
    POWER(Math::pow, BinaryOp::integerPower),
    MAXIMUM(Math::max, Math::max),
    MINIMUM(Math::min, Math::min);

    final DoubleBinaryOperator onDoubles;
    final LongBinaryOperator onLongs;

    BinaryOp(DoubleBinaryOperator onDoubles, LongBinaryOperator onLongs) {
        this.onDoubles = onDoubles;
        this.onLongs = onLongs;
    }

    private static long integerPower(long base, long exponent) {
        if (exponent < 0) {
            throw new IllegalArgumentException("Integers to negative integer powers are not allowed.");
        }
        long result = 1;
        while (exponent > 0) {
            if ((exponent & 1) == 1) result *= base;
            base *= base;
            exponent >>= 1;
        }
        return result;
    }
}
