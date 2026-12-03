import { z } from "zod";

export const CoinInfoSchema = z.object({
  slug: z.string(),
  model_label: z.string(),
  identity: z.object({
    official_name: z.string(),
    name: z.string(),
    denomination: z.number(),
    currency: z.string(),
    series: z.string(),
    emission_year: z.string(),
    minting_years: z.string(),
    issuer: z.string(),
    minter: z.string(),
  }),
  specs: z.object({
    material: z.string(),
    composition: z.string().optional(),
    color: z.string(),
    diameter_mm: z.number().nullable(),
    thickness_mm: z.number().nullable(),
    weight_g: z.number().nullable(),
    shape: z.string(),
    edge: z.string(),
  }),
  design: z.object({
    obverse: z.object({
      description: z.string(),
      inscriptions: z.array(z.string()),
      image_url: z.string(),
    }),
    reverse: z.object({
      description: z.string(),
      inscriptions: z.array(z.string()),
      image_url: z.string(),
    }),
    designer: z.string().optional(),
  }),
  story: z.object({
    title: z.string(),
    origin_region: z.string(),
    paragraphs: z.array(z.string()),
  }),
  history: z.object({
    era: z.string(),
    paragraphs: z.array(z.string()),
  }),
  legal_status: z.object({
    status: z.enum(["berlaku", "ditarik"]),
    withdrawn_date: z.string().optional(),
    legal_basis: z.string().optional(),
    exchangeable: z.boolean(),
    note: z.string(),
  }),
  variants: z.array(
    z.object({
      year: z.string(),
      material: z.string().optional(),
      mintage: z.number().nullable().optional(),
      note: z.string().optional(),
    })
  ),
  collector_value: z.object({
    currency: z.literal("IDR"),
    updated_at: z.string(),
    by_grade: z.array(
      z.object({
        grade: z.enum(["UNC", "XF", "VF", "F"]),
        min: z.number(),
        max: z.number(),
      })
    ),
    source: z.string(),
    disclaimer: z.string(),
  }),
  care: z.object({
    grading_tips: z.array(z.string()),
    storage_tips: z.array(z.string()),
    donts: z.array(z.string()),
  }),
  fun_facts: z.array(z.string()),
  similar_coins: z.array(
    z.object({
      slug: z.string(),
      how_to_differ: z.string(),
    })
  ),
  references: z.array(
    z.object({
      title: z.string(),
      url: z.string().optional(),
      accessed_at: z.string().optional(),
    })
  ),
  verification: z.object({
    verified: z.boolean(),
    verified_by: z.string().optional(),
    verified_at: z.string().optional(),
  }),
});

export const CoinSummarySchema = z.object({
  slug: z.string(),
  model_label: z.string(),
  name: z.string(),
  denomination: z.number(),
  emission_year: z.string(),
  color: z.string(),
  material: z.string(),
  origin_region: z.string(),
  legal_status: z.enum(["berlaku", "ditarik"]),
  thumbnail_url: z.string(),
});

export const PredictResponseSchema = z.object({
  request_id: z.string(),
  status: z.enum(["success", "not_a_coin", "segmentation_failed", "unrecognized", "error"]),
  message: z.string(),
  prediction: z
    .object({
      label: z.string(),
      slug: z.string(),
      name: z.string(),
      confidence: z.number(),
      confidence_level: z.enum(["high", "medium", "low"]).nullable().optional(),
      probabilities: z.array(
        z.object({
          slug: z.string(),
          label: z.string().optional(),
          name: z.string(),
          probability: z.number(),
        })
      ),
    })
    .nullable(),
  coin: CoinInfoSchema.nullable(),
  neighbors: z.array(
    z.object({
      rank: z.number(),
      slug: z.string(),
      name: z.string(),
      coin_id: z.string(),
      distance: z.number(),
      thumbnail_url: z.string().nullable(),
    })
  ),
  features: z
    .object({
      hsv: z.record(z.string(), z.number()),
      glcm: z.record(z.string(), z.number()),
      orb: z.object({ keypoints: z.number() }),
    })
    .nullable(),
  artifacts: z
    .object({
      mask_png_base64: z.string().optional(),
      crop_jpg_base64: z.string().optional(),
      masked_jpg_base64: z.string().optional(),
    })
    .nullable()
    .optional(),
  model: z.record(z.string(), z.unknown()).optional(),
  timing_ms: z.record(z.string(), z.number()).optional(),
});

export const EvaluationBlockSchema = z.object({
  test_size: z.number().nullable().optional(),
  accuracy: z.number().nullable().optional(),
  macro_precision: z.number().nullable().optional(),
  macro_recall: z.number().nullable().optional(),
  macro_specificity: z.number().nullable().optional(),
  macro_f1: z.number().nullable().optional(),
  weighted_precision: z.number().nullable().optional(),
  weighted_recall: z.number().nullable().optional(),
  weighted_specificity: z.number().nullable().optional(),
  weighted_f1: z.number().nullable().optional(),
  target_met: z.boolean().nullable().optional(),
  per_class: z.array(
    z.object({
      label: z.string(),
      slug: z.string(),
      name: z.string(),
      tp: z.number().optional(),
      tn: z.number().optional(),
      fp: z.number().optional(),
      fn: z.number().optional(),
      accuracy: z.number().optional(),
      precision: z.number(),
      recall: z.number(),
      specificity: z.number().optional(),
      f1: z.number(),
      support: z.number(),
    })
  ),
  confusion_matrix: z.object({
    labels: z.array(z.string()),
    matrix: z.array(z.array(z.number())),
  }),
});

export const ModelInfoSchema = z.object({
  algorithm: z.string(),
  model_version: z.string(),
  trained_at: z.string().nullable().optional(),
  best_params: z.record(z.string(), z.unknown()),
  cv_macro_f1: z.number().nullable(),
  orb_bovw_clusters: z.number(),
  total_feature_dims: z.number(),
  rejection_threshold: z.number().nullable().optional(),
  f1_vs_k: z.array(
    z.object({
      k: z.number(),
      train_f1: z.number(),
      val_f1: z.number(),
    })
  ),
  benchmarks: z.array(
    z.object({
      level: z.string(),
      features: z.string(),
      classifier: z.string(),
      cv_macro_f1: z.number(),
      test_accuracy: z.number(),
      test_precision: z.number().optional(),
      test_recall: z.number().optional(),
      test_specificity: z.number().optional(),
      test_macro_f1: z.number(),
    })
  ),
  test: EvaluationBlockSchema,
  cv_oof: EvaluationBlockSchema.nullable().optional(),
  dataset: z.object({
    total_images: z.number(),
    valid_images: z.number(),
    failed_images: z.number(),
    unique_coins: z.number(),
    train_images: z.number(),
    test_images: z.number(),
    classes: z.number(),
  }),
});

export type EvaluationBlock = z.infer<typeof EvaluationBlockSchema>;

export type CoinInfo = z.infer<typeof CoinInfoSchema>;
export type CoinSummary = z.infer<typeof CoinSummarySchema>;
export type PredictResponse = z.infer<typeof PredictResponseSchema>;
export type ModelInfo = z.infer<typeof ModelInfoSchema>;
