package numja;

public enum DType {
    bool,    // boolean[]
    int32,   // int[]
    int64,   // long[]
    float32, // float[]
    float64; //double[]

    public boolean isFloat() {
        return this == float32 || this == float64;
    }

    public boolean isInteger() {
        return this == int32 || this == int64;
    }

    static DType promote(DType a, DType b) {
        if (a == b) return a;
        if (a == bool) return b;
        if (b == bool) return a;
        if (a.isInteger() && b.isInteger()) return int64;
        //float32 cannot hold every int exactly, so NumPy uses float64 here
        return float64;
    }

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
