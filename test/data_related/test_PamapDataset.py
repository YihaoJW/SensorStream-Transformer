import logging
import os
import sys
from pathlib import Path
from unittest import TestCase

import tqdm
from icecream import ic

from DLTransformer.DataPipeline.PamapDataset import PamapDataFactory, PamapEnhancement


class LogTester(TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a custom logger
        cls.logger = logging.getLogger(__name__)
        cls.logger.setLevel(logging.INFO)

        # Create handler (stdout)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)

        # Create formatter and add it to the handler
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)

        # Add the handler to the logger
        if not cls.logger.hasHandlers():
            cls.logger.addHandler(handler)


class TestPamapDataFactory(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_path = Path(os.environ["PAMAP_DATA_DIR"])
        self.time_steps = 50
        self.lag = 30
        self.eval_min_lag = 40
        self.batch_size = 1
        self.train_test_ratio = 4
        self.increment = 5
        self.downsample_rate = 1
        self.start_imu = [3, ]  # total 3,20,27
        self.augment = PamapEnhancement(
            mask_enable_prob=1,
            additional_noise_enable_prob=1,
            abnormal_noise_enable_prob=1,
            mask_ratio=0.1,
            additional_noise_prob=0.1,
            kernel_sz=5,
        )

    def setUp(self):
        self.logger.info("Setting up the PamapDataFactory")
        self.factory = PamapDataFactory(
            load_path=self.load_path,
            time_steps=self.time_steps,
            lag=self.lag,
            min_eval_lag=self.eval_min_lag,
            batch_size=self.batch_size,
            train_test_ratio=self.train_test_ratio,
            increment=self.increment,
            downsample_ratio=self.downsample_rate,
            imus=self.start_imu
        )

    def test_a_check_df_size(self):
        """
        Prepared data should meet constraints
        :return:
        """
        self.factory.prepare_data()
        self.factory.setup()
        minimal_row = self.eval_min_lag * self.time_steps
        # check path_dir
        self.assertTrue(self.load_path.exists(),
                        f"Path {self.load_path} does not exist")

        # check length of train and eval DataFrames
        self.assertGreaterEqual(len(self.factory.train_stack_df),
                                1,
                                "Train DataFrame list must not be empty")
        self.assertGreaterEqual(len(self.factory.eval_stack_df),
                                1,
                                "Eval DataFrame list must not be empty")
        # Check Length
        self.assertEqual(len(self.factory.train_stack_df), len(self.factory.train_stack),
                         "Train and Eval DataFrame lists must have the same counts")
        self.assertEqual(len(self.factory.eval_stack_df), len(self.factory.eval_stack),
                         "Eval and Eval DataFrame lists must have the same counts")
        for idx, (df, ds) in enumerate(zip(self.factory.train_stack_df, self.factory.train_stack)):
            self.assertGreaterEqual(df.shape[0],
                                    minimal_row,
                                    "Train DataFrame does not meet row requirements")
            # row must be multiple of time_steps
            self.assertEqual(df.shape[0] % self.time_steps, 0,
                             "Train DataFrame rows must be multiple of time_steps")
            self.logger.info(f"Train DataFrame {idx} has {df.shape[0]} rows. Dataset length: {len(ds)}")

        for idx, (df, ds) in enumerate(zip(self.factory.eval_stack_df, self.factory.eval_stack)):
            self.assertGreaterEqual(df.shape[0],
                                    minimal_row,
                                    "Eval DataFrame does not meet row requirements")
            # row must be multiple of time_steps
            self.assertEqual(df.shape[0] % self.time_steps, 0,
                             "Eval DataFrame rows must be multiple of time_steps")
            self.logger.info(f"Eval DataFrame {idx} has {df.shape[0]} rows. Dataset length: {len(ds)}")

    def test_c_core_dataset(self):
        """
        Check that the core data is loaded correctly
        :return:
        """
        self.factory.prepare_data()
        self.factory.setup()
        # get one ds to check

        ds, df = self.factory.train_stack[0], self.factory.train_stack_df[0]

        expected_len = (len(df) - self.lag * self.time_steps) // (self.time_steps * self.increment) + 1
        self.assertEqual(len(ds), expected_len,
                         f"Dataset length mismatch: {len(ds)} vs {expected_len}")
        self.logger.info(f"Dataset length: {len(ds), expected_len}")
        shape_lines = lambda tensors, tag: tuple(f"{tag}[{i}] shape: {t.shape}" for i, t in enumerate(tensors))
        x0, y0 = ds[0]
        ref_x_lines = shape_lines(x0, "fx")
        ref_y_lines = shape_lines(y0, "fy")

        for line in (*ref_x_lines, *ref_y_lines):
            self.logger.info(line)

        for idx, (x, y) in enumerate(ds):
            x_shape_lines = shape_lines(x, "fx")
            y_shape_lines = shape_lines(y, "fy")
            self.assertEqual(x_shape_lines, ref_x_lines,
                             f"fx shape mismatch at idx={idx}, expected {ref_x_lines} but got {x_shape_lines}"
                             )
            self.assertEqual(y_shape_lines, ref_y_lines,
                             f"fy shape mismatch at idx={idx}, expected {ref_y_lines} but got {y_shape_lines}"
                             )

        self.logger.info("Core dataset test passed")

    def test_d_augment(self):
        """
        Test the dataset with augmentation
        :return:
        """
        self.logger.info("Test dataset with augmentation")
        self.factory.prepare_data()
        self.factory.setup()

        # Update the transform with augmentation
        self.factory.update_transform(self.augment)

        # Get the data loaders
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()

        # Get a batch from the training data loader
        training_data_next = next(iter(training_dataloader))

        # Check the shapes and data types
        ic(len(training_dataloader))
        ic(len(validation_dataloader))
        ic(len(training_data_next))

        x, y = training_data_next

        # Log the shapes of each tensor in x and y
        shape_lines = lambda tensors, tag: tuple(f"{tag}[{i}] shape: {t.shape}" for i, t in enumerate(tensors))
        x_shape_lines = shape_lines(x, "fx")
        y_shape_lines = shape_lines(y, "fy")

        for line in (*x_shape_lines, *y_shape_lines):
            self.logger.info(line)

        # Check data types
        for i, tensor in enumerate(x):
            self.logger.info(f"x[{i}] dtype: {tensor.dtype}")

        for i, tensor in enumerate(y):
            self.logger.info(f"y[{i}] dtype: {tensor.dtype}")

        self.logger.info("Augmentation test passed")

    def test_e_iter_all_data(self):
        self.factory.prepare_data()
        self.factory.setup()
        self.logger.info("Test iterating over all data")
        train_ds = self.factory.train_dataloader()
        eval_ds = self.factory.val_dataloader()

        # iter though all data to see if an error will raise

        for x, y in tqdm.tqdm(train_ds):
            pass
        for x, y in tqdm.tqdm(eval_ds):
            pass

        self.logger.info("Iterating over all data passed")
