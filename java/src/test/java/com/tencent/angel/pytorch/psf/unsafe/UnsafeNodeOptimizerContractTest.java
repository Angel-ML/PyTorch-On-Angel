package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import org.junit.Test;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Pins the optimizer mapping of the node store, which differs from the row store in one place
 * that is easy to get wrong: {@code AsyncOptim.getType() == 2} is Adagrad for rows
 * ({@code AsyncAdagradFunc}) but the node store applies the AdaDelta rule, because
 * {@code UniversalEmbeddingNode} has no Adagrad slot update in Angel.
 *
 * <p>The two rules are not unrelated — both are {@code slot = factor*slot + (1-factor)*grad^2}
 * followed by {@code w -= eta*grad/sqrt(slot)}, and the only difference is that AdaDelta adds
 * {@code epsilon} under the square root. These tests pin that difference so a later change cannot
 * silently switch the node store to a different algorithm again, and so the deviation stays
 * documented by executable code instead of a comment.</p>
 */
public class UnsafeNodeOptimizerContractTest {
  private static final float ETA = 0.1f;
  private static final float FACTOR = 0.9f;
  private static final float EPSILON = 1e-6f;

  private static UniversalEmbeddingNode node(float[] embeddings, int slotCount, int dim) {
    return new UniversalEmbeddingNode(embeddings, new float[slotCount * dim], slotCount);
  }

  /** Reference Adagrad as the row store applies it ({@code AsyncAdagradFunc}, lambda = 0). */
  private static float adagradRowStep(float weight, float slot, float grad) {
    float updatedSlot = FACTOR * slot + (1 - FACTOR) * grad * grad;
    return weight - grad * ETA / (float) Math.sqrt(updatedSlot);
  }

  /** Reference AdaDelta as {@code UniversalEmbeddingUpdate.adaDeltaUpdate} applies it. */
  private static float adaDeltaStep(float weight, float slot, float grad) {
    float updatedSlot = FACTOR * slot + (1 - FACTOR) * grad * grad;
    return weight - ETA / (float) Math.sqrt(updatedSlot + EPSILON) * grad;
  }

  /**
   * Type 2 on the node store is AdaDelta. The slot is the same exponential smoothing Adagrad uses,
   * so the two rules agree up to epsilon — that is the whole extent of the documented deviation.
   */
  @Test
  public void adagradTypeOnTheNodeStoreAppliesAdaDeltaWithTheSameSlotSmoothing() {
    float grad = 0.4f;
    UniversalEmbeddingNode target = node(new float[]{0.5f}, 1, 1);
    target.getSlotsValues()[0] = 0.25f;
    UnsafeNodeEmbedding.apply(target, new float[]{grad}, 2, 0,
        new float[]{ETA, FACTOR, EPSILON});

    float expectedSlot = FACTOR * 0.25f + (1 - FACTOR) * grad * grad;
    assertEquals("the slot must use the (1-factor)*grad^2 smoothing shared with Adagrad",
        expectedSlot, target.getSlotsValues()[0], 1e-7f);
    assertEquals("type 2 must follow the AdaDelta update",
        adaDeltaStep(0.5f, 0.25f, grad), target.getEmbeddings()[0], 1e-7f);
    assertEquals("without epsilon the node rule is exactly the row Adagrad rule",
        adagradRowStep(0.5f, 0.25f, grad),
        adaDeltaStep(0.5f, 0.25f, grad), 1e-5f);
  }

  /** Epsilon is the only difference, and it must actually be applied — otherwise the two rules
   *  would collapse into one and the documented deviation would be a lie. */
  @Test
  public void adaDeltaEpsilonIsAppliedOnTheNodeStore() {
    float grad = 0.4f;
    float[] weight = {0.5f};
    float[] slot = {0.25f};

    UniversalEmbeddingNode withEpsilon = node(weight.clone(), 1, 1);
    withEpsilon.getSlotsValues()[0] = slot[0];
    UnsafeNodeEmbedding.apply(withEpsilon, new float[]{grad}, 2, 0,
        new float[]{ETA, FACTOR, EPSILON});

    UniversalEmbeddingNode withoutEpsilon = node(weight.clone(), 1, 1);
    withoutEpsilon.getSlotsValues()[0] = slot[0];
    UnsafeNodeEmbedding.apply(withoutEpsilon, new float[]{grad}, 2, 0,
        new float[]{ETA, FACTOR, 0f});

    assertTrue("a larger epsilon must shrink the step",
        withEpsilon.getEmbeddings()[0] > withoutEpsilon.getEmbeddings()[0]);
  }

  /** Adam on the node store reads the bias-correction step from ints[0], not from the type code. */
  @Test
  public void adamTypeOnTheNodeStoreUsesTheStepCountForBiasCorrection() {
    float grad = 0.3f;
    float gamma = 0.999f;
    float beta = 0.9f;
    UniversalEmbeddingNode target = node(new float[]{1.0f}, 2, 1);
    UnsafeNodeEmbedding.apply(target, new float[]{grad}, 3, 7,
        new float[]{ETA, gamma, beta, EPSILON});

    float m = (1 - beta) * grad;
    float v = (1 - gamma) * grad * grad;
    double expected = 1.0 - ETA * (m / (1 - Math.pow(beta, 7)))
        / (Math.sqrt(v / (1 - Math.pow(gamma, 7))) + EPSILON);
    assertArrayEquals(new float[]{(float) expected}, target.getEmbeddings(), 1e-6f);
    assertEquals("moment slot", m, target.getSlotsValues()[0], 1e-7f);
    assertEquals("variance slot", v, target.getSlotsValues()[1], 1e-7f);
  }

  /** A truncated hyper-parameter array must fail loudly instead of reading stale slots. */
  @Test
  public void missingHyperParametersAreRejected() {
    UniversalEmbeddingNode target = node(new float[]{0.5f}, 1, 1);
    try {
      UnsafeNodeEmbedding.apply(target, new float[]{0.1f}, 2, 0, new float[]{ETA, FACTOR});
      throw new AssertionError("apply must reject a truncated hyper-parameter array");
    } catch (IllegalArgumentException expected) {
      assertTrue(expected.getMessage().contains("Missing node optimizer parameters"));
    }
  }
}
