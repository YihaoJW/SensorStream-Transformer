from abc import ABC, abstractmethod, ABCMeta
from typing import Dict, TypedDict, Optional

import numpy as np
from numpy import ndarray
from scipy.ndimage import gaussian_filter1d, convolve
from scipy.stats import norm


class DictDataTransform(ABC):
    @abstractmethod
    def __call__(self, data: Dict[str, np.array]) -> Dict[str, np.array]:
        raise NotImplementedError


class DictRandomEnhancement(DictDataTransform, metaclass=ABCMeta):
    class RandomEnhancementConfig(TypedDict, total=True):
        augment_ratio: float
        mask_enable_prob: float
        mask_ratio: float
        additional_noise_enable_prob: float
        additional_noise_prob: float
        noise_strength: float
        abnormal_noise_enable_prob: float
        abnormal_noise_strength: float
        abnormal_noise_prob: float
        static_offset: float
        kernel_sz: int

    def __init__(self,
                 augment_ratio: float = 0.5,
                 mask_enable_prob: float = 0.6,
                 mask_ratio: float = 0.10,
                 additional_noise_enable_prob: float = 0.8,
                 additional_noise_prob: float = 0.8,
                 noise_strength: float = 0.01,
                 abnormal_noise_enable_prob: float = 0.25,
                 abnormal_noise_strength: float = 0.1,
                 abnormal_noise_prob: float = 0.1,
                 static_offset: float = 0,
                 kernel_sz: int = 5):
        """
        strength is the percentage of the data that is noise
        """
        self.augment_ratio = augment_ratio
        self.additional_noise_enable_prob = additional_noise_enable_prob
        self.noise_strength = noise_strength
        self.abnormal_noise_enable_prob = abnormal_noise_enable_prob
        self.abnormal_noise_strength = abnormal_noise_strength
        self.mask_ratio = mask_ratio
        self.mask_enable_prob = mask_enable_prob
        self.static_offset = static_offset
        self._kernel_sz = kernel_sz
        self._kernel = np.ones((kernel_sz, 1, 1)) / kernel_sz
        self._kernel_fft: Optional[np.ndarray] = None
        self._abnormal_noise_prob = abnormal_noise_prob
        self._additional_noise_prob = additional_noise_prob
        self.abnormal_noise_ppf = self.calculate_ppf(prob=abnormal_noise_prob, kernel_sz=kernel_sz)
        self.additional_noise_ppf = self.calculate_ppf(prob=additional_noise_prob, kernel_sz=kernel_sz)
        super().__init__()

    @abstractmethod
    def __call__(self, data):
        pass

    def vector_augmentation(self, x: ndarray,
                            noise_strength: float,
                            abnormal_noise_strength: float,
                            static_noise: float) -> ndarray:

        if np.random.rand() < self.additional_noise_enable_prob:
            x = self.add_noise(x, noise_strength=noise_strength, static_noise=static_noise)
        if np.random.rand() < self.abnormal_noise_enable_prob:
            x = self.add_abnormal(x, noise_strength=abnormal_noise_strength)
        if np.random.rand() < self.mask_enable_prob:
            x = self.mask_vector(x)
        return x

    def mask_vector(self, x: ndarray) -> ndarray:
        # X Shape [B, T, C, C2]
        mask = np.random.rand(*x.shape[:-1]) > self.mask_ratio
        # Mask has shape [B, T, C]
        original_mask = x[..., -1].astype(np.bool_)
        original_x = x[..., :-1]
        new_mask = (mask & original_mask)[..., np.newaxis]
        new_feature = np.where(new_mask, original_x, 0)
        return np.concatenate([new_feature, new_mask.astype(np.float32)], axis=-1)

    def add_abnormal(self, x: ndarray, noise_strength) -> ndarray:
        # create a noise with the same shape as x and scale it by the strength
        x_being_noised = x[..., :-1]
        abnormal_noise = np.random.randn(*x_being_noised.shape) * noise_strength * x_being_noised
        # create a mask for abnormal noise
        abnormal_mask = self.continues_mask(x_being_noised, ppf=self.abnormal_noise_ppf)
        # add abnormal noise to the data by the mask
        x_being_noised = x_being_noised + abnormal_mask * abnormal_noise
        x = np.concatenate([x_being_noised, x[..., -1:]], axis=-1)
        return x

    def add_noise(self, x: ndarray, noise_strength: float, static_noise: float) -> ndarray:
        # X[T, C, C2]
        # create a noise with the same shape as x and scale it by the strength
        x_being_noised = x[..., :-1]
        noise = np.random.randn(*x_being_noised.shape) * noise_strength * x_being_noised
        # convolution noise with a kernel of gaussian low pass filter length 5
        noise_time = gaussian_filter1d(noise, sigma=0.2, axis=0)
        # create a mask for time-based noise
        time_mask = self.continues_mask(x_being_noised, ppf=self.additional_noise_ppf)
        # create idp noise
        idp_noise = np.random.randn(*x_being_noised.shape) * noise_strength * x_being_noised * 0.5
        if static_noise > 0:
            idp_static_noise = np.random.randn(*x_being_noised.shape) * static_noise
        else:
            idp_static_noise = 0
        # add time-based noise to the data by the mask
        x_being_noised = x_being_noised + time_mask * noise_time
        # add idp noise to the data regardless of the mask
        x_being_noised = x_being_noised + idp_noise + idp_static_noise
        return np.concatenate([x_being_noised, x[..., -1:]], axis=-1)

    def continues_mask(self, x: ndarray, ppf: float = -0.5732) -> ndarray:
        mask_primitive = np.random.randn(*x.shape)
        # [T, C, C2]
        # check kernal size or datashape is small, if not we should use fft
        if mask_primitive.shape[0] < 256 and self.kernel.shape[0] < 256:
            continuous_mask = convolve(mask_primitive, self.kernel, mode='constant')
        else:
            if self._kernel_fft is None or self._kernel_fft.shape[0] != x.shape[0]:  # if we need to update core
                kernel_pad = np.zeros((x.shape[0] - self.kernel.shape[0], 1, 1))
                self._kernel_fft = np.fft.rfft(np.concatenate([self.kernel, kernel_pad], axis=0), axis=0)
            continuous_mask = np.fft.irfft(self._kernel_fft * np.fft.rfft(mask_primitive, axis=0), n=x.shape[0], axis=0)
        continuous_mask = continuous_mask > ppf
        return continuous_mask

    @staticmethod
    def calculate_ppf(prob: float, kernel_sz: int) -> float:
        # N(0,1)
        sigma = 1 / np.sqrt(kernel_sz)
        return norm.ppf(prob, loc=0, scale=sigma)

    @property
    def abnormal_noise_prob(self):
        return self._abnormal_noise_prob

    @abnormal_noise_prob.setter
    def abnormal_noise_prob(self, value):
        self._abnormal_noise_prob = value
        self.abnormal_noise_ppf = self.calculate_ppf(prob=value, kernel_sz=self.kernel_sz)

    @property
    def additional_noise_prob(self):
        return self._additional_noise_prob

    @additional_noise_prob.setter
    def additional_noise_prob(self, value):
        self._additional_noise_prob = value
        self.additional_noise_ppf = self.calculate_ppf(prob=value, kernel_sz=self.kernel_sz)

    @property
    def kernel(self):
        return self._kernel

    @kernel.setter
    def kernel(self, value):
        raise ValueError("kernal cannot be set directly, use kernel_sz instead")

    @property
    def kernel_sz(self):
        return self._kernel_sz

    @kernel_sz.setter
    def kernel_sz(self, value):
        self._kernel_sz = value
        self._kernel = np.ones((value, 1, 1)) / value
        self._kernel_fft = None  # reset
        self.abnormal_noise_ppf = self.calculate_ppf(prob=self.abnormal_noise_prob, kernel_sz=value)
        self.additional_noise_ppf = self.calculate_ppf(prob=self.additional_noise_prob, kernel_sz=value)
