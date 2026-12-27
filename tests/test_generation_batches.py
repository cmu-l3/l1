import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import torch
import verl.utils
from omegaconf import OmegaConf

import main_generation


class GenerationBatchTest(unittest.TestCase):
    def test_exact_and_short_batches(self):
        for n, samples, expected_sizes in [(4, 2, [8]), (5, 1, [8, 8]), (5, 3, [16, 8])]:
            with self.subTest(n=n, samples=samples), tempfile.TemporaryDirectory() as tmp:
                inputs = Path(tmp) / "inputs.parquet"
                output = Path(tmp) / "output.parquet"
                pd.DataFrame({
                    "prompt": [[i] for i in range(n)],
                    "data_source": ["test"] * n,
                    "reward_model": [{"ground_truth": str(i), "num_tokens": i} for i in range(n)],
                }).to_parquet(inputs)
                config = OmegaConf.create({
                    "model": {"path": "unused"},
                    "trainer": {"n_gpus_per_node": 8, "nnodes": 1},
                    "data": {"path": str(inputs), "output_path": str(output), "prompt_key": "prompt",
                             "batch_size": 4, "n_samples": samples},
                    "rollout": {"temperature": 1.0, "prompt_length": 1, "response_length": 1,
                                "tensor_model_parallel_size": 1},
                })
                sizes = []

                def tokenize(chats, **kwargs):
                    self.assertTrue(chats)
                    ids = torch.tensor(chats)
                    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

                def echo(data):
                    sizes.append(len(data))
                    return data

                tokenizer = Mock(pad_token="<pad>", apply_chat_template=tokenize)
                tokenizer.batch_decode = lambda ids, **kwargs: [str(i) for i in ids[:, 0].tolist()]
                tokenizer.encode = lambda text: [0] * (int(text) + 1)
                worker = Mock(world_size=8, generate_sequences=echo)
                with patch.object(verl.utils, "hf_tokenizer", return_value=tokenizer), \
                     patch.object(main_generation.ray, "remote"), \
                     patch.multiple(main_generation, RayWorkerGroup=Mock(return_value=worker),
                                    RayClassWithInitArgs=Mock(), RayResourcePool=Mock(),
                                    copy_local_path_from_hdfs=Mock(),
                                    select_reward_fn=lambda _: lambda a, b: float(a == b)):
                    main_generation.main.__wrapped__(config)

                self.assertEqual(sizes, expected_sizes)
                results = pd.read_parquet(output)
                self.assertEqual([list(r) for r in results.responses], [[str(i)] * samples for i in range(n)])
