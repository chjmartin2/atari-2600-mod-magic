import unittest
import numpy as np
from validation.experiment_shared_vq import instrument,assign,refine,book_loss,replace_samples,grouped
from modmagic.sample_codec import decode
from modmagic.convert import Prepared


class SharedVQTests(unittest.TestCase):
    def test_existing_integer_format_and_partial_blocks(self):
        shapes=np.zeros((16,16),dtype=np.int8)
        shapes[1]=np.arange(-8,8)*8
        book=shapes.tobytes()
        pcm=np.concatenate((shapes[1],((shapes[1].astype(int)*7)>>4).astype(np.int8)))[:23]
        item=instrument(1,pcm,np.ones(23),book)
        codes,loss=assign(item,book)
        self.assertEqual(loss,0)
        np.testing.assert_array_equal(decode(book+codes.tobytes(),23),pcm)
        self.assertTrue(np.all(item.weights.ravel()[23:]==0))

    def test_read_weights_ignore_unheard_values(self):
        rng=np.random.default_rng(21)
        shapes=rng.integers(-128,128,(16,16),dtype=np.int8);shapes[0]=0;book=shapes.tobytes()
        a=rng.integers(-128,128,128,dtype=np.int8);b=a.copy();b[1::2]=127
        weights=np.ones(128);weights[1::2]=0
        x=assign(instrument(1,a,weights,book),book)
        y=assign(instrument(1,b,weights,book),book)
        np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[1],y[1])

    def test_refinement_keeps_silence_and_best_measured_objective(self):
        rng=np.random.default_rng(2)
        shapes=rng.integers(-128,128,(16,16),dtype=np.int8);shapes[0]=0;book=shapes.tobytes()
        items=[instrument(i,np.rint(70*np.sin(np.arange(1000)*freq)).astype(np.int8),np.ones(1000),book)
               for i,freq in enumerate((.12,.16),1)]
        refined=refine(items,book,3)
        self.assertEqual(refined[:16],bytes(16))
        self.assertLessEqual(book_loss(items,refined),book_loss(items,book))
        self.assertEqual(refined,refine(items,book,3))

    def test_shared_headers_preserve_non_vq_payload_and_geometry(self):
        book=bytes(256);item=instrument(1,np.zeros(35,dtype=np.int8),np.ones(35),book)
        original=Prepared(np.zeros(35,dtype=np.int16),book+bytes(3),35,16,3)
        other=Prepared(np.ones(10,dtype=np.int16),bytes([1]*10),10,8,2)
        baseline=[other,original,other]
        result=replace_samples(baseline,[item],[book],np.array([0]))
        self.assertIs(result[2],other);self.assertEqual(result[1].divide,3)
        self.assertEqual(result[1].packed[:256],book);self.assertEqual(len(result[1].packed),259)
        self.assertEqual(result[1].loop_start,35)

    def test_grouped_search_accepts_fixed_starts_and_rejects_duplicates(self):
        book=bytes(256)
        items=[instrument(i,np.zeros(32,dtype=np.int8),np.ones(32),book) for i in (1,2)]
        with self.assertRaises(ValueError):grouped(items,2,initial_indices=[0,0])
        books,groups=grouped(items,2,rounds=1,initial_indices=[0,1])
        self.assertEqual(len(books),2);self.assertEqual(len(groups),2)
        self.assertTrue(all(len(b)==256 and b[:16]==bytes(16) for b in books))


if __name__=='__main__':unittest.main()
