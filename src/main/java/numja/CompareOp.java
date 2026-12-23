package numja;

// Comparisons of two values. The result is a bool array.
enum CompareOp {
    GREATER, GREATER_EQUAL, LESS, LESS_EQUAL, EQUAL, NOT_EQUAL;

    boolean test(double x, double y) {
        switch (this) {
            case GREATER: return x > y;
            case GREATER_EQUAL: return x >= y;
            case LESS: return x < y;
            case LESS_EQUAL: return x <= y;
            case EQUAL: return x == y;
            default: return x != y;
        }
    }

    boolean test(long x, long y) {
        switch (this) {
            case GREATER: return x > y;
            case GREATER_EQUAL: return x >= y;
            case LESS: return x < y;
            case LESS_EQUAL: return x <= y;
            case EQUAL: return x == y;
            default: return x != y;
        }
    }
}
