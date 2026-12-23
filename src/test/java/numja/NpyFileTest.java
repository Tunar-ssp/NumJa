package numja;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

// The files in resources/expected/npy were written by real NumPy.
class NpyFileTest {
    @TempDir
    Path folder;

    private byte[] numpyFile(String name) throws IOException {
        try (InputStream in = getClass().getResourceAsStream("/expected/npy/" + name + ".npy")) {
            return in.readAllBytes();
        }
    }

    private ndarray load(byte[] content) throws IOException {
        Path file = folder.resolve("file.npy");
        Files.write(file, content);
        return np.load(file.toString());
    }

    @ParameterizedTest
    @ValueSource(strings = {"float64", "float32", "int64", "int32", "bool", "scalar", "empty"})
    void savingALoadedFileGivesTheSameBytesAsNumPy(String name) throws IOException {
        byte[] original = numpyFile(name);
        Path copy = folder.resolve("copy.npy");
        np.save(copy.toString(), load(original));
        assertArrayEquals(original, Files.readAllBytes(copy));
    }

    @ParameterizedTest
    @ValueSource(strings = {"float64", "fortran", "big_endian", "version2"})
    void readsEveryLayout(String name) throws IOException {
        ndarray expected = np.arange(24).reshape(2, 3, 4).divide(7);
        Expected.assertSame(expected, load(numpyFile(name)));
    }

    @Test
    void readsTheRightDtypes() throws IOException {
        assertEquals(np.int32, load(numpyFile("int32")).dtype());
        assertEquals(12344, load(numpyFile("int64")).getLong(-1));
        assertEquals(2.5, load(numpyFile("scalar")).item());
        assertArrayEquals(new int[] {0, 3}, load(numpyFile("empty")).shape());
    }

    @Test
    void savesViewsAndAddsTheExtension() throws IOException {
        ndarray view = np.arange(12).reshape(3, 4).T().get("::-1, 1:");
        np.save(folder.resolve("view").toString(), view);
        assertTrue(np.arrayEqual(view, np.load(folder.resolve("view.npy").toString())));
    }

    @Test
    void wrongFilesGiveAnError() throws IOException {
        assertThrows(IOException.class, () -> load(new byte[] {1, 2, 3}));
        assertThrows(IOException.class, () -> load(new byte[100]));
        IOException e = assertThrows(IOException.class, () -> load(numpyFile("unsupported")));
        assertTrue(e.getMessage().contains("dtype <c16"));
        byte[] cut = java.util.Arrays.copyOf(numpyFile("float64"), 150);
        assertThrows(IOException.class, () -> load(cut));
    }
}
