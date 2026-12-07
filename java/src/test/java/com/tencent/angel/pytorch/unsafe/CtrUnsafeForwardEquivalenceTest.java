package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.ml.math2.matrix.CooLongFloatMatrix;
import com.tencent.angel.pytorch.Torch;
import com.tencent.angel.pytorch.torch.TorchModel;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.Parameterized;
import org.w3c.dom.Element;
import org.w3c.dom.Node;

import javax.xml.parsers.DocumentBuilderFactory;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.Assert.*;
import static org.junit.Assume.assumeTrue;

/** Real CTR fixtures exercise heap, packed, explicit-owner and serving prediction. */
@RunWith(Parameterized.class)
public class CtrUnsafeForwardEquivalenceTest {
  private static final String FLAG = "angel.pytorch.unsafe.enable";
  private static final String[] PARAMETERS = {"bias", "weights", "embedding", "mats"};
  private static final float TOL = 1e-5f;
  private final String name;
  private String previousFlag;
  private final Map<String, Object> seed = new LinkedHashMap<>();
  private float[] reference;
  private long model;

  @Parameterized.Parameters(name = "{0}")
  public static Collection<Object[]> models() {
    return Arrays.asList(new Object[][]{{"lr"}, {"fm"}, {"deepfm"}, {"dcn"}, {"xdeepfm"},
        {"pnn"}, {"afm"}, {"wide_deep"}, {"attention"}, {"multihead"}, {"deepfm_fields"},
        {"dcn_fields"}, {"wide_deep_fields"}, {"xdeepfm_fields"}});
  }

  public CtrUnsafeForwardEquivalenceTest(String name) { this.name = name; }

  @Before public void load() throws Exception {
    previousFlag = System.getProperty(FLAG);
    String library = System.getProperty("angel.pytorch.unsafe.test.library");
    String fixtures = System.getProperty("angel.pytorch.unsafe.test.fixtures");
    assumeTrue("native library and fixtures must be configured", library != null && fixtures != null);
    System.load(library);
    Path directory = Paths.get(fixtures);
    Path xml = directory.resolve(name + ".xml");
    assertTrue("Missing required CTR fixture " + xml, Files.isRegularFile(xml));
    DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
    factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
    Element root = factory.newDocumentBuilder().parse(xml.toFile()).getDocumentElement();
    Node inputs = root.getElementsByTagName("params").item(0);
    for (Node n = inputs.getFirstChild(); n != null; n = n.getNextSibling()) {
      if (n instanceof Element) {
        Element element = (Element) n;
        seed.put(element.getAttribute("key"), decode(element));
      }
    }
    Element expected = (Element) root.getElementsByTagName("expected").item(0);
    reference = (float[]) decode((Element) expected.getElementsByTagName("array").item(0));
    Path stored = Paths.get(root.getAttribute("model"));
    model = Torch.initPtr((Files.isRegularFile(stored) ? stored : directory.resolve(name + ".pt")).toString());
  }

  @After public void release() {
    try {
      if (model != 0) Torch.destroyPtr(model);
    } finally {
      UnsafePSBatch.closeCurrent();
      if (previousFlag == null) System.clearProperty(FLAG);
      else System.setProperty(FLAG, previousFlag);
    }
  }

  @Test public void packedForwardMatchesReferenceAcrossBatchSizes() {
    for (int rows : new int[]{2, 1, 3, 2}) {
      Map<String, Object> input = resized(rows);
      float[] expected = Torch.forward(model, input, false);
      if (rows == (Integer) seed.get("batch_size")) {
        assertArrayEquals(name + " heap vs PyTorch", reference, expected, TOL);
      }
      try (UnsafeV3Params packed = UnsafeV3Params.acquire(input)) {
        assertArrayEquals(name + " V3 rows=" + rows, expected,
            Torch.forwardV3(model, packed.address(), false), TOL);
      }
    }
  }

  @Test public void explicitOwnerIgnoresAmbientBuffersAndStaysReadOnly() throws Exception {
    System.setProperty(FLAG, "true");
    UnsafePSBatch ambient = poisonedAmbient();
    UnsafePSBatch owner = new UnsafePSBatch();
    try {
      Map<String, Object> input = new LinkedHashMap<>(seed);
      input.put(UnsafePSBatch.KEY, owner);
      for (String key : PARAMETERS) {
        if (seed.containsKey(key)) {
          float[] values = (float[]) seed.get(key);
          OneDimFloatArray buffer = owner.floats(key, values.length);
          buffer.bulkPut(0, values, 0, values.length);
          input.put(key, buffer);
        }
      }
      try (UnsafeV3Params packed = UnsafeV3Params.acquire(input)) {
        for (String key : PARAMETERS) {
          if (seed.containsKey(key)) {
            assertEquals(key + " must be borrowed without copying", owner.find(key).getStructAddress(),
                ((IUnsafeStruct) packed.params().get(key)).getStructAddress());
          }
        }
        assertArrayEquals(name + " borrowed V3", reference,
            Torch.forwardV3(model, packed.address(), false), TOL);
      }
      CooLongFloatMatrix batch = batch(seed);
      assertArrayEquals(name + " owner wrapper", reference,
          wrapper().forwardUnsafe(owner, (Integer) seed.get("batch_size"), batch,
              (Integer) seed.getOrDefault("embedding_dim", 0), (int[]) seed.get("mats_sizes"),
              (long[]) seed.get("fields")), TOL);
      assertFalse("JNI must not close the caller's owner", owner.isClosed());
      assertSame("ambient owner must not be substituted or closed", ambient, UnsafePSBatch.current());
      for (String key : PARAMETERS) {
        if (seed.containsKey(key)) {
          assertArrayEquals(name + " read-only " + key, (float[]) seed.get(key),
              owner.find(key).getJavaArray(), 0f);
          assertTrue(key + " ambient poison was changed", Float.isNaN(ambient.find(key).get(0)));
        }
      }
    } finally {
      owner.close();
      UnsafePSBatch.closeCurrent();
    }
    assertEquals("owner storage must drain after prediction", 0L, owner.totalAllocatedBytesDeep());
  }

  @Test public void malformedBackwardThrowsJavaExceptionAndJvmRemainsUsable() {
    assertThrows(IllegalArgumentException.class, () -> Torch.backwardV3(model, 0L));
    Map<String, Object> input = new LinkedHashMap<>(seed);
    float[] values = (float[]) seed.get("values");
    assertTrue("Fixture must contain nonempty sparse values", values.length > 0);
    input.put("values", Arrays.copyOf(values, values.length - 1));
    input.put("targets", new float[(Integer) seed.get("batch_size")]);
    try (UnsafeV3Params packed = UnsafeV3Params.acquire(input)) {
      assertThrows(IllegalArgumentException.class, () -> Torch.backwardV3(model, packed.address()));
    }
    try (UnsafeV3Params valid = UnsafeV3Params.acquire(seed)) {
      assertArrayEquals(reference, Torch.forwardV3(model, valid.address(), false), TOL);
    }
  }

  @Test public void servingForwardMatchesTheHeapEntry() {
    Map<String, Object> input = new LinkedHashMap<>(seed);
    for (String key : PARAMETERS) input.remove(key);
    input.remove("mats_sizes");
    input.remove("embedding_dim");
    input.remove("targets");
    float[] expected = Torch.forward(model, input, true);
    assertArrayEquals(name + " repeated heap serving", expected, Torch.forward(model, input, true), TOL);
    try (UnsafeV3Params packed = UnsafeV3Params.acquire(input)) {
      assertArrayEquals(name + " serving V3", expected, Torch.forwardV3(model, packed.address(), true), TOL);
    }
  }

  @Test public void callerInputsArePreservedWithUnsafeEnabledOrDisabled() throws Exception {
    UnsafePSBatch ambient = poisonedAmbient();
    Method forward = TorchModel.class.getDeclaredMethod("forwardParams", Map.class, boolean.class);
    forward.setAccessible(true);
    TorchModel torch = wrapper();
    for (String enabled : new String[]{"false", "true"}) {
      System.setProperty(FLAG, enabled);
      Map<String, Object> input = new LinkedHashMap<>(seed);
      assertArrayEquals(name + " initial-input wrapper unsafe=" + enabled, reference,
          (float[]) forward.invoke(torch, input, false), TOL);
      for (String key : PARAMETERS) {
        if (seed.containsKey(key)) {
          assertSame("caller heap buffer identity changed", seed.get(key), input.get(key));
          assertTrue("ambient buffer changed", Float.isNaN(ambient.find(key).get(0)));
        }
      }
      assertSame("ambient batch changed", ambient, UnsafePSBatch.current());
    }
  }

  private UnsafePSBatch poisonedAmbient() {
    UnsafePSBatch ambient = UnsafePSBatch.begin();
    for (String key : PARAMETERS) {
      if (seed.containsKey(key)) {
        int length = ((float[]) seed.get(key)).length;
        OneDimFloatArray buffer = ambient.floats(key, length);
        for (int i = 0; i < length; i++) buffer.put(i, Float.NaN);
      }
    }
    return ambient;
  }

  private TorchModel wrapper() throws Exception {
    Constructor<TorchModel> constructor = TorchModel.class.getDeclaredConstructor();
    constructor.setAccessible(true);
    TorchModel torch = constructor.newInstance();
    Field pointer = TorchModel.class.getDeclaredField("ptr");
    pointer.setAccessible(true);
    pointer.setLong(torch, model);
    return torch;
  }

  private static CooLongFloatMatrix batch(Map<String, Object> input) {
    long[] feats = (long[]) input.get("feats");
    long maximum = 0;
    for (long feature : feats) maximum = Math.max(maximum, feature);
    return new CooLongFloatMatrix((long[]) input.get("index"), feats, (float[]) input.get("values"),
        new int[]{(Integer) input.get("batch_size"), Math.toIntExact(maximum + 1)});
  }

  private Map<String, Object> resized(int rows) {
    int sourceRows = (Integer) seed.get("batch_size");
    int entriesPerRow = ((long[]) seed.get("index")).length / sourceRows;
    int entries = entriesPerRow * rows;
    Map<String, Object> input = new LinkedHashMap<>(seed);
    input.put("batch_size", rows);
    long[] indices = new long[entries];
    for (int i = 0; i < entries; i++) indices[i] = i / entriesPerRow;
    input.put("index", indices);
    for (String key : new String[]{"feats", "fields"}) {
      if (seed.containsKey(key)) {
        long[] source = (long[]) seed.get(key);
        long[] output = new long[entries];
        for (int i = 0; i < entries; i++) output[i] = source[i % source.length];
        input.put(key, output);
      }
    }
    for (String key : new String[]{"values", "weights", "embedding"}) {
      if (seed.containsKey(key)) {
        float[] source = (float[]) seed.get(key);
        float[] output = new float[source.length / sourceRows * rows];
        for (int i = 0; i < output.length; i++) output[i] = source[i % source.length];
        input.put(key, output);
      }
    }
    input.remove("targets");
    return input;
  }

  private static Object decode(Element element) {
    if ("scalar".equals(element.getTagName())) return Integer.parseInt(element.getAttribute("value"));
    String text = element.getTextContent().trim();
    String[] values = text.isEmpty() ? new String[0] : text.split("\\s+");
    switch (element.getAttribute("dtype")) {
      case "float": {
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) result[i] = Float.parseFloat(values[i]);
        return result;
      }
      case "long": {
        long[] result = new long[values.length];
        for (int i = 0; i < values.length; i++) result[i] = Long.parseLong(values[i]);
        return result;
      }
      case "int": {
        int[] result = new int[values.length];
        for (int i = 0; i < values.length; i++) result[i] = Integer.parseInt(values[i]);
        return result;
      }
      default: throw new IllegalArgumentException("Unsupported CTR fixture dtype");
    }
  }
}
