package numja;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

// Reads and writes NumPy's .npy format:
//   the bytes 0x93 "NUMPY", a version, the length of the header,
//   the header (a Python dict as text, with dtype and shape), then the raw values.
final class NpyFile {
    private static final byte[] MAGIC = {(byte) 0x93, 'N', 'U', 'M', 'P', 'Y'};
    private static final Pattern HEADER = Pattern.compile(
        "'descr':\\s*'([^']+)'.*'fortran_order':\\s*(True|False).*'shape':\\s*\\(([^)]*)\\)");

    private NpyFile() {}

    static void save(Path file, ndarray a) throws IOException {
        String shape = Arrays.toString(a.shape).replace('[', '(').replace(']', ')');
        if (a.ndim() == 1) shape = "(" + a.shape[0] + ",)";
        String header = "{'descr': '" + code(a.dtype()) + "', 'fortran_order': False, 'shape': " + shape + ", }";
        // NumPy leaves room so that the first size can grow later, and pads until the values start
        // at a multiple of 64 bytes.
        if (a.ndim() > 0) header += " ".repeat(21 - String.valueOf(a.shape[0]).length());
        int start = MAGIC.length + 4 + header.length() + 1;
        header += " ".repeat((64 - start % 64) % 64) + "\n";

        int itemSize = itemSize(a.dtype());
        long bytes = MAGIC.length + 4 + header.length() + (long) a.size() * itemSize;
        ByteBuffer out = ByteBuffer.allocate(Math.toIntExact(bytes)).order(ByteOrder.LITTLE_ENDIAN);
        out.put(MAGIC).put((byte) 1).put((byte) 0).putShort((short) header.length());
        out.put(header.getBytes(StandardCharsets.US_ASCII));
        ndarray packed = a.copy();
        for (int i = 0; i < a.size(); i++) {
            switch (a.dtype()) {
                case float64: out.putDouble(packed.readDouble(i)); break;
                case float32: out.putFloat((float) packed.readDouble(i)); break;
                case int64: out.putLong(packed.readLong(i)); break;
                case int32: out.putInt((int) packed.readLong(i)); break;
                default: out.put((byte) packed.readLong(i));
            }
        }
        Files.write(file, out.array());
    }

    static ndarray load(Path file) throws IOException {
        ByteBuffer in = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        byte[] magic = new byte[MAGIC.length];
        if (in.remaining() < 12) throw new IOException(file + " is not a .npy file");
        in.get(magic);
        if (!Arrays.equals(magic, MAGIC)) throw new IOException(file + " is not a .npy file");

        int version = in.get();
        in.get(); // minor version, always 0
        int headerLength = version == 1 ? in.getShort() & 0xFFFF : in.getInt();
        if (headerLength < 0 || headerLength > in.remaining()) throw new IOException(file + " is damaged");
        byte[] header = new byte[headerLength];
        in.get(header);
        Matcher match = HEADER.matcher(new String(header, StandardCharsets.UTF_8));
        if (!match.find()) throw new IOException(file + " has a header that NumJa cannot read");

        String code = match.group(1);
        DType type = null;
        for (DType candidate : DType.values()) {
            if (code.substring(1).equals(code(candidate).substring(1))) type = candidate;
        }
        if (type == null) throw new IOException(file + " has dtype " + code + ", which NumJa does not support");
        if (code.charAt(0) == '>') in.order(ByteOrder.BIG_ENDIAN);

        int[] shape = Arrays.stream(match.group(3).split(",")).map(String::trim).filter(s -> !s.isEmpty())
            .mapToInt(Integer::parseInt).toArray();
        // Fortran order is column by column: read it with the shape reversed, then transpose.
        boolean fortran = match.group(2).equals("True");
        ndarray result = new ndarray(type, fortran ? reversed(shape) : shape);
        if (in.remaining() < (long) result.size() * itemSize(type)) throw new IOException(file + " is damaged");
        for (int i = 0; i < result.size(); i++) {
            switch (type) {
                case float64: result.writeDouble(i, in.getDouble()); break;
                case float32: result.writeDouble(i, in.getFloat()); break;
                case int64: result.writeLong(i, in.getLong()); break;
                case int32: result.writeLong(i, in.getInt()); break;
                default: result.writeLong(i, in.get());
            }
        }
        return fortran ? result.T() : result;
    }

    private static int[] reversed(int[] shape) {
        int[] result = new int[shape.length];
        for (int i = 0; i < shape.length; i++) {
            result[i] = shape[shape.length - 1 - i];
        }
        return result;
    }

    // '<' means that the lowest byte comes first.
    private static String code(DType type) {
        switch (type) {
            case float64: return "<f8";
            case float32: return "<f4";
            case int64: return "<i8";
            case int32: return "<i4";
            default: return "|b1";
        }
    }

    private static int itemSize(DType type) {
        return code(type).charAt(2) - '0';
    }
}
