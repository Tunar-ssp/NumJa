package numja;

// The type of the numbers inside an array. Each one is stored in its own kind of Java array.
public enum DType {
    bool,    // boolean[]
    int32,   // int[]
    int64,   // long[]
    float32, // float[]
    float64; // double[]

    public boolean isFloat() {
        return this == float32 || this == float64;
    }

    public boolean isInteger() {
        return this == int32 || this == int64;
    }

    // The type of the result when two arrays are combined, for example int32 + float64 = float64.
    static DType promote(DType a, DType b) {
        if (a == b) return a;
        if (a == bool) return b;
        if (b == bool) return a;
        if (a.isInteger() && b.isInteger()) return int64;
        // What is left has a float in it. float32 cannot hold every int32 or float64 exactly,
        // so NumPy uses float64 for all these pairs.
        return float64;
    }

    // Math like exp and division needs floats. Whole numbers and bools become float64.
    DType toFloat() {
        return isFloat() ? this : float64;
    }

    Object newArray(int length) {
        switch (this) {
            case bool: return new boolean[length];
            case int32: return new int[length];
            case int64: return new long[length];
            case float32: return new float[length];
            default: return new double[length];
        }
    }
}
