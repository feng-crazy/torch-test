import torch
import unittest
from your_module import pad_vector  # 假设函数在your_module.py中

class TestPadVector(unittest.TestCase):
    def setUp(self):
        # 设置随机种子以便复现结果
        torch.manual_seed(42)
    
    def test_2d_input_no_padding_needed(self):
        """测试2D输入，不需要填充的情况"""
        vector = torch.randn(5, 10)  # (batch_size, features)
        new_dim = 10
        result = pad_vector(vector, new_dim)
        self.assertEqual(result.shape, (5, 10))
        self.assertTrue(torch.allclose(vector, result))
    
    def test_2d_input_with_padding(self):
        """测试2D输入，需要填充的情况"""
        vector = torch.randn(5, 8)  # (batch_size, features)
        new_dim = 10
        result = pad_vector(vector, new_dim)
        self.assertEqual(result.shape, (5, 10))
        self.assertTrue(torch.allclose(vector, result[..., :8]))
        self.assertTrue(torch.all(result[..., 8:] == 0))
    
    def test_3d_input_no_padding_needed(self):
        """测试3D输入，不需要填充的情况"""
        vector = torch.randn(3, 5, 7)  # (batch_size, seq_len, features)
        new_dim = 7
        result = pad_vector(vector, new_dim)
        self.assertEqual(result.shape, (3, 5, 7))
        self.assertTrue(torch.allclose(vector, result))
    
    def test_3d_input_with_padding(self):
        """测试3D输入，需要填充的情况"""
        vector = torch.randn(3, 5, 4)  # (batch_size, seq_len, features)
        new_dim = 6
        result = pad_vector(vector, new_dim)
        self.assertEqual(result.shape, (3, 5, 6))
        self.assertTrue(torch.allclose(vector, result[..., :4]))
        self.assertTrue(torch.all(result[..., 4:] == 0))
    
    def test_empty_tensor(self):
        """测试空张量输入"""
        vector = torch.randn(0, 5)  # 空张量
        new_dim = 10
        result = pad_vector(vector, new_dim)
        self.assertEqual(result.shape, (0, 10))
    
    def test_device_consistency(self):
        """测试设备一致性"""
        if torch.cuda.is_available():
            vector = torch.randn(5, 8, device='cuda')
            new_dim = 10
            result = pad_vector(vector, new_dim)
            self.assertEqual(result.device, vector.device)

if __name__ == '__main__':
    unittest.main()