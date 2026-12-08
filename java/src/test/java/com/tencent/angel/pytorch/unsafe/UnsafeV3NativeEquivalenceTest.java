package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.ml.math2.matrix.CooLongFloatMatrix;
import com.tencent.angel.pytorch.Torch;
import com.tencent.angel.pytorch.torch.TorchModel;
import org.junit.Test;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.Node;
import org.w3c.dom.NodeList;

import javax.xml.parsers.DocumentBuilderFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.Assert.*;
import static org.junit.Assume.assumeTrue;

/**
 * End-to-end check of the V3 JNI entry points on real TorchScript models: the off-heap path
 * through {@link UnsafeV3Params} must give the same numbers as the heap-map path, and the
 * heap path must reproduce the PyTorch reference stored with the fixture (which validates
 * that the inputs are built correctly in the first place).
 *
 * <p>Skipped unless the native library and the model fixtures are provided:</p>
 * <pre>
 *   java -Djava.library.path=&lt;native-build&gt;:&lt;scatter-build&gt;:&lt;torch&gt;/lib \
 *        -Dangel.pytorch.unsafe.test.library=&lt;native-build&gt;/libtorch_angel.so \
 *        -Dangel.pytorch.unsafe.test.fixtures=java/target/unsafe-model-fixtures \
 *        ... org.junit.runner.JUnitCore UnsafeV3NativeEquivalenceTest
 * </pre>
 * Fixtures are produced by {@code java/src/test/resources/unsafe_model_fixtures.py}.
 */
public class UnsafeV3NativeEquivalenceTest {
  private static final String LIB = System.getProperty("angel.pytorch.unsafe.test.library");
  private static final String FIXTURES = System.getProperty("angel.pytorch.unsafe.test.fixtures");
  private static final float TOL = 1e-5f;

  private static void loadNative() {
    assumeTrue("set -Dangel.pytorch.unsafe.test.library and -Dangel.pytorch.unsafe.test.fixtures",
        LIB != null && FIXTURES != null);
    System.load(LIB);
  }

  private static final class Case {
    final Path model;
    final Map<String, Object> params = new LinkedHashMap<>();
    final float[] expected;
    /** PyTorch loss and gradients of the training step, recorded by the fixture. */
    final float loss;
    final Map<String, Object> gradients = new LinkedHashMap<>();
    Case(Element root, Path dir) {
      Path stored = Paths.get(root.getAttribute("model"));
      // The recorded path is absolute; fall back to the copy next to the XML.
      model = Files.exists(stored) ? stored : dir.resolve(root.getAttribute("name") + ".pt");
      NodeList inputs = root.getElementsByTagName("params").item(0).getChildNodes();
      for (int i = 0; i < inputs.getLength(); i++) {
        Node node = inputs.item(i);
        if (node instanceof Element) params.put(attr(node, "key"), decode((Element) node));
      }
      Element out = (Element) root.getElementsByTagName("expected").item(0);
      Element value = (Element) out.getFirstChild();
      // The backward-only GATNE fixtures store a tuple, not a single forward tensor.
      expected = "array".equals(value.getTagName()) ? (float[]) decode(value) : null;
      Element lossNode = (Element) root.getElementsByTagName("loss").item(0);
      loss = lossNode == null ? Float.NaN : Float.parseFloat(attr(lossNode, "value"));
      NodeList grads = root.getElementsByTagName("gradients").item(0).getChildNodes();
      for (int i = 0; i < grads.getLength(); i++) {
        Node node = grads.item(i);
        if (node instanceof Element) gradients.put(attr(node, "key"), decode((Element) node));
      }
    }
  }

  private static String attr(Node node, String name) {
    return node.getAttributes().getNamedItem(name).getNodeValue();
  }

  private static Object decode(Element e) {
    if (e.getTagName().equals("scalar")) return Integer.parseInt(attr(e, "value"));
    if (e.getTagName().equals("list")) {
      java.util.List<Object> rows = new java.util.ArrayList<>();
      for (Node n = e.getFirstChild(); n != null; n = n.getNextSibling()) {
        if (n instanceof Element) rows.add(decode((Element) n));
      }
      if (rows.get(0) instanceof float[]) return rows.toArray(new float[0][]);
      if (rows.get(0) instanceof int[]) return rows.toArray(new int[0][]);
      if (rows.get(0) instanceof long[]) return rows.toArray(new long[0][]);
      throw new IllegalArgumentException("Unsupported fixture list type");
    }
    String[] parts = e.getTextContent().trim().split("\\s+");
    String dtype = attr(e, "dtype");
    switch (dtype) {
      case "float":
        return floats(e.getTextContent());
      case "int": {
        int[] a = new int[parts.length];
        for (int i = 0; i < a.length; i++) a[i] = Integer.parseInt(parts[i]);
        return a;
      }
      case "long": {
        long[] a = new long[parts.length];
        for (int i = 0; i < a.length; i++) a[i] = Long.parseLong(parts[i]);
        return a;
      }
      case "double": {
        double[] a = new double[parts.length];
        for (int i = 0; i < a.length; i++) a[i] = Double.parseDouble(parts[i]);
        return a;
      }
      default:
        throw new IllegalArgumentException("Unsupported fixture dtype " + dtype);
    }
  }

  private static float[] floats(String text) {
    String[] parts = text.trim().split("\\s+");
    float[] a = new float[parts.length];
    for (int i = 0; i < a.length; i++) a[i] = Float.parseFloat(parts[i]);
    return a;
  }

  /** Fresh arrays every time: both paths overwrite the parameter buffers with gradients. */
  @SuppressWarnings("unchecked") private static <T> T copy(Object value) {
    if (value instanceof float[]) return (T) ((float[]) value).clone();
    if (value instanceof long[]) return (T) ((long[]) value).clone();
    if (value instanceof int[]) return (T) ((int[]) value).clone();
    if (value instanceof double[]) return (T) ((double[]) value).clone();
    if (value instanceof Object[]) {
      Object[] rows = ((Object[]) value).clone();
      for (int i = 0; i < rows.length; i++) rows[i] = copy(rows[i]);
      return (T) rows;
    }
    return (T) value;
  }

  private static Map<String, Object> params(Case c) {
    Map<String, Object> params = new HashMap<>();
    for (Map.Entry<String, Object> e : c.params.entrySet()) params.put(e.getKey(), copy(e.getValue()));
    if (params.get("targets") instanceof long[]) {
      long[] labels = (long[]) params.get("targets");
      float[] targets = new float[labels.length];
      for (int i = 0; i < targets.length; i++) targets[i] = labels[i];
      params.put("targets", targets);
    }
    return params;
  }

  private static Case fixture(String name) throws Exception {
    Path dir = Paths.get(FIXTURES);
    Path xml = dir.resolve(name + ".xml");
    assumeTrue("fixture " + xml + " not found", Files.exists(xml));
    DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
    factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
    Document document = factory.newDocumentBuilder().parse(xml.toFile());
    return new Case(document.getDocumentElement(), dir);
  }

  private static float[] offHeapFloats(UnsafeV3Params v3, String key) {
    Object value = v3.params().get(key);
    assertTrue(key + " was not packed off-heap: " + value, value instanceof OneDimFloatArray);
    return ((OneDimFloatArray) value).getJavaArray();
  }

  private static void assertSame(String what, float[] expected, float[] actual) {
    assertEquals(what + " length", expected.length, actual.length);
    for (int i = 0; i < expected.length; i++) {
      assertEquals(what + "[" + i + "]", expected[i], actual[i], TOL);
    }
  }

  @Test public void unsafeDispatchConfigurationIsCapturedPerBorrowAndCanBeRefreshed() throws Exception {
    loadNative();
    String flag = "angel.pytorch.unsafe.enable";
    String previous = System.getProperty(flag);
    Boolean previousScope = UnsafePSBatch.scopedUnsafeEnabled();
    java.lang.reflect.Method enabled = TorchModel.class.getDeclaredMethod("unsafeEnabled");
    enabled.setAccessible(true);
    java.lang.reflect.Field queueField = TorchModel.class.getDeclaredField("modelsQueue");
    queueField.setAccessible(true);
    Object previousQueue = queueField.get(null);
    java.util.concurrent.BlockingQueue<TorchModel> queue = new java.util.concurrent.LinkedBlockingQueue<>();
    try {
      UnsafePSBatch.setScopedUnsafeEnabled(null);
      TorchModel model = wrapNativeModel(0L);
      System.setProperty(flag, "false");
      assertEquals(Boolean.FALSE, enabled.invoke(model));
      System.setProperty(flag, "true");
      assertEquals("Mid-borrow changes must not query the property again", Boolean.FALSE, enabled.invoke(model));
      model.refreshUnsafeConfiguration();
      assertEquals(Boolean.TRUE, enabled.invoke(model));
      UnsafePSBatch.setScopedUnsafeEnabled(Boolean.FALSE);
      assertEquals(Boolean.FALSE, enabled.invoke(model));
      UnsafePSBatch.setScopedUnsafeEnabled(null);
      queue.add(model);
      queueField.set(null, queue);
      System.setProperty(flag, "false");
      TorchModel borrowed = TorchModel.get();
      try {
        org.junit.Assert.assertSame(model, borrowed);
        assertEquals("A new borrow must refresh the switch", Boolean.FALSE, enabled.invoke(borrowed));
      } finally { TorchModel.put(borrowed); }
    } finally {
      queueField.set(null, previousQueue);
      UnsafePSBatch.setScopedUnsafeEnabled(previousScope);
      if (previous == null) System.clearProperty(flag); else System.setProperty(flag, previous);
    }
  }

  @Test public void biSageAndHgatInferenceReturnTheModelOnceAndOnlyPullUsedWeights() throws Exception {
    loadNative();
    Case c = fixture("gcn");
    long nativeModel = Torch.initPtr(c.model.toString());
    java.lang.reflect.Field queueField = TorchModel.class.getDeclaredField("modelsQueue");
    java.lang.reflect.Field pathField = TorchModel.class.getDeclaredField("path");
    queueField.setAccessible(true);
    pathField.setAccessible(true);
    Object previousQueue = queueField.get(null);
    String previousPath = (String) pathField.get(null);
    java.util.concurrent.BlockingQueue<TorchModel> queue = new java.util.concurrent.LinkedBlockingQueue<>();
    queue.add(wrapNativeModel(nativeModel));
    String oldEnable = System.getProperty("angel.pytorch.unsafe.enable");
    String oldDirect = System.getProperty("angel.pytorch.unsafe.v3.direct");
    try {
      queueField.set(null, queue);
      System.setProperty("angel.pytorch.unsafe.enable", "true");
      System.setProperty("angel.pytorch.unsafe.v3.direct", "true");
      for (boolean specialized : new boolean[]{false, true}) {
        int[] pulls = new int[2];
        com.tencent.angel.pytorch.graph.gcn.BiSAGEPSModel model =
            new com.tencent.angel.pytorch.graph.gcn.BiSAGEPSModel(null, null, null, null, null) {
          @Override public int weightSize() { return 1; }
          @Override public float[] readWeights() { pulls[0]++; return new float[]{1f}; }
          @Override public int readWeightsUnsafe(OneDimFloatArray output) {
            pulls[1]++;
            output.fill(1f);
            return 0;
          }
        };
        com.tencent.angel.pytorch.graph.gcn.BiSAGEPartition partition = specialized
            ? new com.tencent.angel.pytorch.graph.gcn.HGATPartition(0, new long[0], new int[]{0}, new long[0], c.model.toString(), false, "dense")
            : new com.tencent.angel.pytorch.graph.gcn.BiSAGEPartition(0, new long[0], new int[]{0}, new long[0], c.model.toString(), false, "dense");
        scala.collection.Iterator<?> iterator = partition.genEmbedding(1, model, 1, 1, 1, 1, 1, 0, 0, 0, false);
        assertFalse(iterator.hasNext());
        assertEquals(specialized ? 1 : 0, pulls[0]);
        assertEquals(specialized ? 0 : 1, pulls[1]);
        assertEquals(1, queue.size());
        TorchModel borrowed = TorchModel.get();
        try {
          assertFalse(iterator.hasNext());
          ((AutoCloseable) iterator).close();
          assertEquals("Exhausted iterator must not requeue a model that was borrowed again", 0, queue.size());
        } finally { TorchModel.put(borrowed); }
      }
    } finally {
      queueField.set(null, previousQueue);
      pathField.set(null, previousPath);
      if (oldEnable == null) System.clearProperty("angel.pytorch.unsafe.enable");
      else System.setProperty("angel.pytorch.unsafe.enable", oldEnable);
      if (oldDirect == null) System.clearProperty("angel.pytorch.unsafe.v3.direct");
      else System.setProperty("angel.pytorch.unsafe.v3.direct", oldDirect);
      Torch.destroyPtr(nativeModel);
    }
  }

  @Test public void ctrBackwardV3MatchesTheHeapPath() throws Exception {
    loadNative();
    Case c = fixture("lr");
    long model = Torch.initPtr(c.model.toString());
    try {
      // 1. The heap path reproduces PyTorch, so the inputs below are built correctly.
      assertSame("forward vs PyTorch", c.expected, Torch.forward(model, params(c), false));

      // 2. Heap-map backward: gradients are written back into the arrays, and both the
      //    loss and the gradients must reproduce PyTorch.
      Map<String, Object> heap = params(c);
      float heapLoss = Torch.backward(model, heap);
      assertEquals("heap loss vs PyTorch", c.loss, heapLoss, TOL);
      assertSame("heap d(bias) vs PyTorch", (float[]) c.gradients.get("bias"), (float[]) heap.get("bias"));
      assertSame("heap d(weights) vs PyTorch", (float[]) c.gradients.get("weights"), (float[]) heap.get("weights"));

      // 3. Off-heap backward through the packed struct; no PS batch, so the copies live in
      //    the reusable struct.
      UnsafePSBatch.closeCurrent();
      float v3Loss;
      float[] v3Weights, v3Bias;
      try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params(c))) {
        v3Loss = Torch.backwardV3(model, v3.address());
        v3Weights = offHeapFloats(v3, "weights");
        v3Bias = offHeapFloats(v3, "bias");
      }
      assertEquals("loss", heapLoss, v3Loss, TOL);
      assertSame("d(weights)", (float[]) heap.get("weights"), v3Weights);
      assertSame("d(bias)", (float[]) heap.get("bias"), v3Bias);
    } finally { Torch.destroyPtr(model); UnsafePSBatch.closeCurrent(); }
  }

  /**
   * A native failure inside {@code Torch.backward} must fail the task, not the executor. The entry
   * point is a plain JNI function: before the function-try-block was added, a C++ exception (a
   * TorchScript error, or the gradient-buffer length check in {@code set_grads}) crossed the JNI
   * boundary, reached {@code std::terminate} and dumped core. Feeding a gradient buffer whose
   * length disagrees with the model reproduces that path.
   */
  @Test public void heapBackwardReportsANativeFailureInsteadOfAborting() throws Exception {
    loadNative();
    Case c = fixture("lr");
    long model = Torch.initPtr(c.model.toString());
    try {
      Map<String, Object> heap = params(c);
      float[] weights = (float[]) heap.get("weights");
      heap.put("weights", java.util.Arrays.copyOf(weights, weights.length + 1));
      try {
        Torch.backward(model, heap);
        fail("a gradient buffer that does not match the model must be rejected");
      } catch (IllegalArgumentException expected) {
        assertNotNull("the failure must carry a diagnostic message", expected.getMessage());
        assertTrue("the message must not be empty: " + expected.getMessage(),
            expected.getMessage().length() > 0);
      }
    } finally { Torch.destroyPtr(model); UnsafePSBatch.closeCurrent(); }
  }

  @Test public void graphExecMethodV3MatchesTheHeapPath() throws Exception {
    loadNative();
    Case c = fixture("gcn");
    long model = Torch.initPtr(c.model.toString());
    try {
      for (String method : new String[]{"forward_", "embedding_"}) {
        // 1. Heap path against PyTorch (only forward_ has a stored reference).
        Map<String, Object> heapParams = params(c);
        Object heap = Torch.gcnExecMethod(model, method, heapParams, false);
        if (method.equals("forward_")) assertSame("gcn forward vs PyTorch", c.expected, (float[]) heap);

        // 2. Off-heap path through the packed struct.
        UnsafePSBatch.closeCurrent();
        Object v3;
        try (UnsafeV3Params packed = UnsafeV3Params.acquire(params(c))) {
          v3 = Torch.gcnExecMethodV3(model, method, packed.address(), false);
        }
        assertEquals(method + " result type", heap.getClass(), v3.getClass());
        if (heap instanceof float[]) assertSame(method, (float[]) heap, (float[]) v3);
        else assertArrayEquals(method, (long[]) heap, (long[]) v3);
      }
    } finally { Torch.destroyPtr(model); UnsafePSBatch.closeCurrent(); }
  }

  @Test public void graphBackwardKeepsGatneAndSparseWritebackOnTheCorrectStorage() throws Exception {
    loadNative();
    String flag = "angel.pytorch.unsafe.enable";
    String previous = System.getProperty(flag);
    System.setProperty(flag, "true");
    try {
      checkGraphBackward(fixture("gatne"), false, true);
      checkGraphBackward(fixture("gatne_sparse"), true, true);
      checkGraphBackward(fixture("sage_sparse"), true, false);
    } finally {
      if (previous == null) System.clearProperty(flag);
      else System.setProperty(flag, previous);
    }
  }

  @Test public void deterministicGraphBackwardsMatchReferenceAndLegacy() throws Exception {
    loadNative();
    for (String name : new String[]{"gcn", "gcn2", "sigmoid_sage", "sage", "gat", "rgcn", "edgeprop",
        "gamlp", "dgi", "unsup_sage", "bisage_production", "unsup_bisage", "han", "igmc"}) {
      Case c = fixture(name);
      long model = Torch.initPtr(c.model.toString());
      try {
        Map<String, Object> heap = params(c);
        float oldLoss = Torch.gcnBackward(model, heap, false);
        assertEquals(name + " reference loss", c.loss, oldLoss, TOL);
        try (UnsafeV3Params packed = UnsafeV3Params.acquire(params(c))) {
          float newLoss = Torch.gcnBackwardV3(model, packed.address(), false);
          assertEquals(name + " V3 loss", oldLoss, newLoss, TOL);
          assertSame(name + " gradient", (float[]) c.gradients.get("weights"), offHeapFloats(packed, "weights"));
          assertSame(name + " V2/V3 gradient", (float[]) heap.get("weights"), offHeapFloats(packed, "weights"));
        }
      } finally {
        Torch.destroyPtr(model);
      }
    }
  }

  @Test public void gcnSampledNodesExceedSupervisedBatch() throws Exception {
    loadNative();
    for (String name : new String[]{"gcn_minibatch_edge_index", "gcn_minibatch_first_edge_index"}) {
      Case c = fixture(name);
      long model = Torch.initPtr(c.model.toString());
      try {
        Map<String, Object> heap = params(c);
        float loss = Torch.gcnBackward(model, heap, false);
        assertEquals(name + " loss", c.loss, loss, TOL);
        assertSame(name + " gradient", (float[]) c.gradients.get("weights"), (float[]) heap.get("weights"));
        Map<String, Object> explicitV2 = params(c);
        assertEquals(name + " V2 loss", loss, Torch.gcnBackwardV2(model, explicitV2, false), TOL);
        try (UnsafeV3Params packed = UnsafeV3Params.acquire(params(c))) {
          assertEquals(name + " V3 loss", loss, Torch.gcnBackwardV3(model, packed.address(), false), TOL);
          assertSame(name + " V3 gradient", (float[]) heap.get("weights"), offHeapFloats(packed, "weights"));
        }
        assertSame(name + " forward", c.expected,
            (float[]) Torch.gcnExecMethod(model, "forward_", params(c), false));
      } finally { Torch.destroyPtr(model); }
    }
  }

  @Test public void heapGraphErrorsBecomeJavaExceptionsAndModelRemainsUsable() throws Exception {
    loadNative();
    Case c = fixture("gcn_minibatch_first_edge_index");
    long model = Torch.initPtr(c.model.toString());
    try {
      for (int attempt = 0; attempt < 3; attempt++) {
        Map<String, Object> invalid = params(c);
        float[] originalWeights = ((float[]) invalid.get("weights")).clone();
        invalid.put("targets", new float[]{0, 1});
        try {
          Torch.gcnBackward(model, invalid, false);
          fail("Invalid targets must throw a Java exception");
        } catch (RuntimeException expected) {
          assertTrue(expected.getMessage().contains("batch_size"));
        }
        assertSame("No gradient writeback on failure", originalWeights, (float[]) invalid.get("weights"));
        assertEquals("Recovery after failure", c.loss, Torch.gcnBackward(model, params(c), false), TOL);
      }
      try {
        Torch.gcnExecMethod(model, "missing_graph_method", params(c), false);
        fail("Unknown method must throw a Java exception");
      } catch (RuntimeException expected) {
        assertTrue(expected.getMessage().contains("missing_graph_method"));
      }
      assertSame("Exec recovery", c.expected,
          (float[]) Torch.gcnExecMethod(model, "forward_", params(c), false));
    } finally { Torch.destroyPtr(model); }
  }

  @Test public void ctrForwardWithAnEmbeddingListIsNotRoutedThroughV3() {
    Map<String, Object> params = new HashMap<>();
    params.put("batch_size", 1);
    assertTrue("Plain BIAS_WEIGHT* layouts are served by forwardV3",
        UnsafeV3Params.supportsCtrForward(params));
    params.put("embeddings", new float[]{1f});
    assertTrue(UnsafeV3Params.supportsCtrForward(params));
    params.put("embeddings_array", new float[][]{{1f}});
    params.put("embeddings_sizes", new int[]{1});
    assertFalse("forwardV3 rejects EMBEDDINGS_MATS models: keep the heap forward",
        UnsafeV3Params.supportsCtrForward(params));
    params.remove("embeddings_array");
    assertTrue(UnsafeV3Params.supportsCtrForward(params));
  }

  @Test public void heapGraphRejectsAWeightBufferThatDoesNotMatchTheModel() throws Exception {
    loadNative();
    Case c = fixture("gcn_minibatch_first_edge_index");
    long model = Torch.initPtr(c.model.toString());
    try {
      // set_gcn_parameters copies exactly the model's parameter count from the Java array.
      for (int delta : new int[] {-1, 1}) {
        Map<String, Object> invalid = params(c);
        float[] weights = (float[]) invalid.get("weights");
        invalid.put("weights", java.util.Arrays.copyOf(weights, weights.length + delta));
        try {
          Torch.gcnBackward(model, invalid, false);
          fail("A weight buffer of the wrong length must be rejected before it is read");
        } catch (IllegalArgumentException expected) {
          assertTrue(expected.getMessage(), expected.getMessage().contains("weights"));
        }
      }
      assertEquals("Recovery after rejection", c.loss, Torch.gcnBackward(model, params(c), false), TOL);
    } finally { Torch.destroyPtr(model); }
  }

  @Test public void hgatEmbeddingsMatchLegacyWithoutRandomNegativeSampling() throws Exception {
    loadNative();
    for (String name : new String[]{"hgat", "hgat_sparse"}) {
      Case c = fixture(name);
      long model = Torch.initPtr(c.model.toString());
      try {
        for (String method : new String[]{"user_embedding_", "item_embedding_"}) {
          boolean sparse = name.endsWith("_sparse");
          Map<String, Object> inputs = params(c);
          inputs.remove("second_u_edge_index");
          inputs.remove("second_i_edge_index");
          float[] expected = (float[]) Torch.gcnExecMethod(model, method, inputs, sparse);
          try (UnsafeV3Params packed = UnsafeV3Params.acquire(inputs)) {
            assertSame(name + " " + method, expected,
                (float[]) Torch.gcnExecMethodV3(model, method, packed.address(), sparse));
          }
        }
      } finally {
        Torch.destroyPtr(model);
      }
    }
  }

  @Test public void graphInferencePacksHeapInputsIntoV3() throws Exception {
    loadNative();
    String flag = "angel.pytorch.unsafe.enable";
    String previous = System.getProperty(flag);
    System.setProperty(flag, "true");
    try {
      for (String name : new String[]{"gcn2", "sage", "gat", "rgcn", "edgeprop", "gamlp", "han", "igmc"}) {
        Case c = fixture(name);
        long model = Torch.initPtr(c.model.toString());
        try {
          Map<String, Object> inputs = params(c);
          inputs.remove("targets");
          assertTrue(name + " V3 route", UnsafeV3Params.supportsGraphExec(inputs, "forward_"));
          float[] expected = (float[]) Torch.gcnExecMethod(model, "forward_", params(c), false);
          assertSame(name + " forward", expected, wrapNativeModel(model).gcnForward(inputs));
        } finally {
          Torch.destroyPtr(model);
        }
      }
    } finally {
      if (previous == null) System.clearProperty(flag);
      else System.setProperty(flag, previous);
    }
  }

  @Test public void ctrModelWritesDirectlyToExplicitBatchBuffers() throws Exception {
    loadNative();
    for (String name : new String[]{"lr", "deepfm_fields"}) {
      Case c = fixture(name);
      long model = Torch.initPtr(c.model.toString());
      try (UnsafePSBatch owner = new UnsafePSBatch()) {
        TorchModel torch = wrapNativeModel(model);
        Map<String, Object> values = params(c);
        for (String key : c.gradients.keySet()) ownerFloats(owner, key, (float[]) values.get(key));
        int batchSize = (Integer) values.get("batch_size");
        CooLongFloatMatrix batch = new CooLongFloatMatrix((long[]) values.get("index"),
            (long[]) values.get("feats"), (float[]) values.get("values"), new int[]{batchSize, 6});
        float loss = torch.backwardUnsafe(owner, batchSize, batch,
            (Integer) values.getOrDefault("embedding_dim", 0), (int[]) values.get("mats_sizes"),
            (long[]) values.get("fields"), (float[]) values.get("targets"));
        assertEquals(name + " loss", c.loss, loss, TOL);
        for (Map.Entry<String, Object> grad : c.gradients.entrySet()) {
          assertSame(name + " " + grad.getKey(), (float[]) grad.getValue(),
              owner.find(grad.getKey()).getJavaArray());
        }
      } finally { Torch.destroyPtr(model); }
    }
  }

  @Test public void singleGraphSparseIdsRemainBookkeepingAcrossPredictionAndBackward() throws Exception {
    loadNative();
    Case c = fixture("sage_sparse");
    String flag = "angel.pytorch.unsafe.enable";
    String previous = System.getProperty(flag);
    long model = Torch.initPtr(c.model.toString());
    try {
      TorchModel torch = wrapNativeModel(model);
      for (String enabled : new String[]{"false", "true"}) {
        System.setProperty(flag, enabled);
        int[] ids = {7, 11};
        Map<String, Object> predict = params(c);
        predict.put("feats", ids);
        float[] input = (float[]) predict.get("x");
        assertSame("forward", c.expected, torch.gcnForward(predict));
        assertArrayEquals((long[]) Torch.gcnExecMethod(model, "predict_", params(c), false),
            (long[]) torch.gcnPredict(predict));
        org.junit.Assert.assertSame("feature IDs retained after predict", ids, predict.get("feats"));
        org.junit.Assert.assertSame("input remains caller-owned", input, predict.get("x"));

        Map<String, Object> backward = params(c);
        backward.put("feats", ids);
        float[] gradients = (float[]) backward.get("x");
        float[] weights = (float[]) backward.get("weights");
        assertEquals("loss", c.loss, torch.gcnBackward(backward, true), TOL);
        org.junit.Assert.assertSame("feature IDs retained after backward", ids, backward.get("feats"));
        org.junit.Assert.assertSame("feature gradient storage", gradients, backward.get("x"));
        org.junit.Assert.assertSame("weight gradient storage", weights, backward.get("weights"));
        for (Map.Entry<String, Object> gradient : c.gradients.entrySet()) {
          assertGraphGradient(gradient.getKey(), gradient.getValue(), backward.get(gradient.getKey()));
        }
      }
    } finally {
      Torch.destroyPtr(model);
      if (previous == null) System.clearProperty(flag);
      else System.setProperty(flag, previous);
    }
  }

  @Test public void graphHeapViewPreservesCtrAndHeterogeneousFeats() throws Exception {
    loadNative();
    java.lang.reflect.Method method = TorchModel.class.getDeclaredMethod("heapInputs", Map.class);
    method.setAccessible(true);
    for (Object feats : new Object[]{new long[]{7, 11}, new float[][]{{1f, 2f}}}) {
      Map<String, Object> values = new HashMap<>();
      values.put("feats", feats);
      values.put("x", new float[]{1f, 2f});
      org.junit.Assert.assertSame(values, method.invoke(null, values));
      org.junit.Assert.assertSame(feats, values.get("feats"));
    }
    Map<String, Object> dgi = new HashMap<>();
    int[] ids = {7, 11};
    float[] positive = {1f, 2f};
    dgi.put("feats", ids);
    dgi.put("pos_x", positive);
    Map<?, ?> view = (Map<?, ?>) method.invoke(null, dgi);
    assertFalse(view.containsKey("feats"));
    org.junit.Assert.assertSame(ids, dgi.get("feats"));
    org.junit.Assert.assertSame(positive, view.get("pos_x"));
  }

  @Test public void typedGraphOutputAdoptsNativeLengthAndReleasesItsLease() throws Exception {
    loadNative();
    Case c = fixture("gcn");
    long model = Torch.initPtr(c.model.toString());
    try (UnsafeV3Params params = UnsafeV3Params.acquire(params(c))) {
      float[] expected = (float[]) Torch.gcnExecMethodV3(model, "embedding_", params.address(), false);
      try (OneDimFloatArray output = new OneDimFloatArray(Math.addExact(expected.length, 5))) {
        long address = wrapNativeModel(model).gcnExecMethodV3ToUnsafe("embedding_", params.address(), output, false);
        assertEquals(output.getStructAddress(), address);
        assertEquals(expected.length, output.getArrayLen());
        assertEquals(0, output.leaseCount());
        assertSame("native output", expected, output.getJavaArray());
      }
    } finally { Torch.destroyPtr(model); }
  }

  private static TorchModel wrapNativeModel(long model) throws Exception {
    java.lang.reflect.Constructor<TorchModel> ctor = TorchModel.class.getDeclaredConstructor();
    ctor.setAccessible(true);
    TorchModel torch = ctor.newInstance();
    java.lang.reflect.Field ptr = TorchModel.class.getDeclaredField("ptr");
    ptr.setAccessible(true);
    ptr.setLong(torch, model);
    return torch;
  }

  private static void checkGraphBackward(Case c, boolean sparse, boolean gatne) throws Exception {
    long model = Torch.initPtr(c.model.toString());
    try (UnsafePSBatch owner = new UnsafePSBatch()) {
      TorchModel torch = wrapNativeModel(model);
      Map<String, Object> heap = params(c);
      heap.put(UnsafePSBatch.KEY, owner);
      float heapLoss = graphBackward(torch, heap, sparse, gatne);
      assertEquals("heap loss vs PyTorch", c.loss, heapLoss, TOL);
      for (Map.Entry<String, Object> g : c.gradients.entrySet()) {
        assertGraphGradient(g.getKey(), g.getValue(), heap.get(g.getKey()));
      }

      Map<String, Object> mixed = params(c);
      mixed.put("weights", ownerFloats(owner, "weights", (float[]) mixed.get("weights")));
      assertThrows(IllegalArgumentException.class, () -> graphBackward(torch, mixed, sparse, gatne));

      Map<String, Object> direct = params(c);
      direct.put(UnsafePSBatch.KEY, owner);
      try (TwoDimFloatArray features = new TwoDimFloatArray(
          direct.get("feats") == null ? 0 : ((float[][]) direct.get("feats")).length)) {
        for (String key : c.gradients.keySet()) {
          Object initial = direct.get(key);
          if (initial instanceof float[]) {
            direct.put(key, ownerFloats(owner, key, (float[]) initial));
          } else {
            float[][] rows = (float[][]) initial;
            for (int row = 0; row < rows.length; row++) features.put(row, rows[row]);
            direct.put(key, features);
          }
        }
        float directLoss = graphBackward(torch, direct, sparse, gatne);
        assertEquals("direct loss vs heap", heapLoss, directLoss, TOL);
        Map<String, Object> result = new HashMap<>(direct);
        UnsafeV3Params.materializeHeap(result);
        for (String key : c.gradients.keySet()) {
          assertGraphGradient(key, heap.get(key), result.get(key));
        }
      }
    } finally { Torch.destroyPtr(model); }
  }

  private static float graphBackward(TorchModel torch, Map<String, Object> map, boolean sparse, boolean gatne) {
    return gatne ? torch.gatneBackward(map, sparse) : torch.gcnBackward(map, sparse);
  }

  private static OneDimFloatArray ownerFloats(UnsafePSBatch owner, String key, float[] values) {
    OneDimFloatArray buffer = owner.floats(key, values.length);
    buffer.bulkPut(0, values, 0, values.length);
    return buffer;
  }

  public static void main(String[] args) throws Exception {
    if (LIB == null || FIXTURES == null) {
      throw new IllegalArgumentException("Set angel.pytorch.unsafe.test.library and angel.pytorch.unsafe.test.fixtures");
    }
    loadNative();
    Case lr = fixture("lr");
    Case gcn = fixture("gcn");
    long lrModel = Torch.initPtr(lr.model.toString());
    long gcnModel = Torch.initPtr(gcn.model.toString());
    try {
      for (int rows : new int[]{2, 1024, 8192}) {
        compareBatch(lr, lrModel, rows, true);
        compareBatch(gcn, gcnModel, rows, false);
      }
    } finally {
      Torch.destroyPtr(gcnModel);
      Torch.destroyPtr(lrModel);
    }
  }

  private static volatile float sampledResult;

  private static void compareBatch(Case c, long model, int rows, boolean training) {
    Map<String, Object> heap = params(c);
    heap.put("batch_size", rows);
    if (training) {
      for (String key : new String[]{"weights", "values", "targets"}) {
        float[] seed = (float[]) c.params.get(key);
        float[] data = new float[seed.length * rows / 2];
        for (int i = 0; i < data.length; i++) data[i] = seed[i % seed.length];
        heap.put(key, data);
      }
      long[] feature = new long[rows * 3];
      long[] index = new long[feature.length];
      for (int i = 0; i < index.length; i++) {
        index[i] = i / 3;
        feature[i] = i % 6;
      }
      heap.put("index", index);
      heap.put("feats", feature);
    } else {
      heap.remove("targets");
      float[] seed = (float[]) c.params.get("x");
      float[] data = new float[seed.length * rows / 2];
      for (int i = 0; i < data.length; i++) data[i] = seed[i % seed.length];
      long[] edges = new long[rows * 4];
      int half = edges.length / 2;
      for (int i = 0; i < half; i++) {
        int base = (i / 4) * 2;
        edges[i] = base + i % 4 / 2;
        edges[i + half] = base + i % 2;
      }
      heap.put("x", data);
      heap.put("edge_index", edges);
    }
    float[] initialWeights = ((float[]) heap.get("weights")).clone();
    float[] initialBias = training ? ((float[]) heap.get("bias")).clone() : null;
    try (UnsafeV3Params packed = UnsafeV3Params.acquire(heap)) {
      if (training) {
        assertEquals("loss", Torch.backward(model, heap), Torch.backwardV3(model, packed.address()), TOL);
        assertSame("bias", (float[]) heap.get("bias"), offHeapFloats(packed, "bias"));
        assertSame("weights", (float[]) heap.get("weights"), offHeapFloats(packed, "weights"));
      } else {
        assertSame("embedding", (float[]) Torch.gcnExecMethod(model, "embedding_", heap, false),
            (float[]) Torch.gcnExecMethodV3(model, "embedding_", packed.address(), false));
      }
    }

    int warmup = 250;
    int samples = 500;
    for (boolean packedOnly : new boolean[]{true, false}) {
      long[][] elapsed = new long[2][samples];
      try (UnsafeV3Params packed = packedOnly ? UnsafeV3Params.acquire(heap) : null) {
        for (int i = -warmup; i < samples; i++) {
          for (int leg = 0; leg < 2; leg++) {
            int arm = (leg + i) & 1;
            if (training) {
              if (arm == 1 && packedOnly) {
                restoreUnsafe(packed, "bias", initialBias);
                restoreUnsafe(packed, "weights", initialWeights);
              } else {
                System.arraycopy(initialBias, 0, heap.get("bias"), 0, initialBias.length);
                System.arraycopy(initialWeights, 0, heap.get("weights"), 0, initialWeights.length);
              }
            }
            long start = System.nanoTime();
            float result;
            if (arm == 0) {
              result = training ? Torch.backward(model, heap)
                  : ((float[]) Torch.gcnExecMethod(model, "embedding_", heap, false))[0];
            } else if (packedOnly) {
              result = training ? Torch.backwardV3(model, packed.address())
                  : ((float[]) Torch.gcnExecMethodV3(model, "embedding_", packed.address(), false))[0];
            } else {
              try (UnsafeV3Params perCall = UnsafeV3Params.acquire(heap)) {
                if (training) {
                  result = Torch.backwardV3(model, perCall.address());
                  ((OneDimFloatArray) perCall.params().get("bias")).bulkGet(0,
                      (float[]) heap.get("bias"), 0, initialBias.length);
                  ((OneDimFloatArray) perCall.params().get("weights")).bulkGet(0,
                      (float[]) heap.get("weights"), 0, initialWeights.length);
                } else {
                  result = ((float[]) Torch.gcnExecMethodV3(model, "embedding_", perCall.address(), false))[0];
                }
              }
            }
            long duration = System.nanoTime() - start;
            sampledResult = result;
            if (i >= 0) elapsed[arm][i] = duration;
          }
        }
      }
      assertTrue("benchmark result must be finite", Float.isFinite(sampledResult));
      for (int arm = 0; arm < 2; arm++) {
        long total = 0;
        for (long duration : elapsed[arm]) total += duration;
        java.util.Arrays.sort(elapsed[arm]);
        System.out.printf(java.util.Locale.ROOT,
            "JNI %s rows=%d mode=%s path=%s samples=%d p50_us=%.3f p95_us=%.3f calls_s=%.0f%n",
            training ? "lr-backward" : "gcn-embedding", rows, packedOnly ? "prepared" : "heap-boundary",
            arm == 0 ? "heap" : "unsafe", samples, elapsed[arm][samples / 2] / 1000.0,
            elapsed[arm][(int) Math.ceil(samples * .95) - 1] / 1000.0, samples * 1e9 / total);
      }
    }
  }

  private static void restoreUnsafe(UnsafeV3Params packed, String key, float[] values) {
    ((OneDimFloatArray) packed.params().get(key)).bulkPut(0, values, 0, values.length);
  }

  private static void assertGraphGradient(String key, Object expected, Object actual) {
    if (expected instanceof float[]) {
      assertSame(key, (float[]) expected, (float[]) actual);
    } else {
      float[][] a = (float[][]) expected, b = (float[][]) actual;
      assertEquals(key + " rows", a.length, b.length);
      for (int row = 0; row < a.length; row++) assertSame(key + "[" + row + "]", a[row], b[row]);
    }
  }
}
