//! `Tensor`: an f32 n-d array that records how it was made, so gradients can
//! flow back through it (reverse-mode automatic differentiation).
//!
//! * Leaf tensors made with [`Tensor::param`] have `requires_grad = true`.
//! * Every op on tensors that need gradients stores a small backward closure.
//! * [`Tensor::backward`] on a scalar walks the graph in reverse topological
//!   order and accumulates `.grad()` on every leaf.
//! * Inside [`no_grad`] nothing is recorded (inference is cheaper).

use std::cell::{Cell, Ref, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Guard returned by [`no_grad`]; gradient recording resumes when it is dropped.
pub struct NoGradGuard(bool);

/// Turn off graph recording until the returned guard is dropped (like `torch.no_grad()`).
pub fn no_grad() -> NoGradGuard {
    NoGradGuard(GRAD_ENABLED.with(|g| g.replace(false)))
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|g| g.set(self.0));
    }
}

pub(crate) fn grad_enabled() -> bool {
    GRAD_ENABLED.with(|g| g.get())
}

/// Given the gradient of the output, return one optional gradient per parent.
pub(crate) type BackFn = Box<dyn Fn(&[f32]) -> Vec<Option<Vec<f32>>>>;

struct Node {
    parents: Vec<Tensor>,
    back: BackFn,
}

pub(crate) struct Inner {
    data: RefCell<Vec<f32>>,
    shape: Vec<usize>,
    grad: RefCell<Option<Vec<f32>>>,
    requires_grad: bool,
    node: Option<Node>,
}

/// Cheap to clone (reference-counted); clones share data and gradient.
#[derive(Clone)]
pub struct Tensor(pub(crate) Rc<Inner>);

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let d = self.data();
        let shown: Vec<_> = d.iter().take(8).collect();
        write!(f, "Tensor(shape={:?}, requires_grad={}, data={:?}{})", self.shape(), self.requires_grad(), shown, if d.len() > 8 { " …" } else { "" })
    }
}

impl Tensor {
    fn make(data: Vec<f32>, shape: &[usize], requires_grad: bool, node: Option<Node>) -> Tensor {
        assert_eq!(data.len(), shape.iter().product::<usize>(), "data length {} does not match shape {:?}", data.len(), shape);
        Tensor(Rc::new(Inner { data: RefCell::new(data), shape: shape.to_vec(), grad: RefCell::new(None), requires_grad, node }))
    }

    /// A constant tensor (no gradient).
    pub fn new(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Self::make(data, shape, false, None)
    }
    /// A trainable leaf tensor (gradient is accumulated in `.grad()`).
    pub fn param(data: Vec<f32>, shape: &[usize]) -> Tensor {
        Self::make(data, shape, true, None)
    }
    pub fn zeros(shape: &[usize]) -> Tensor {
        Self::new(vec![0.0; shape.iter().product()], shape)
    }

    /// Result of an op: records `back` only when a parent needs a gradient.
    pub(crate) fn from_op(data: Vec<f32>, shape: &[usize], parents: Vec<Tensor>, back: BackFn) -> Tensor {
        let rg = grad_enabled() && parents.iter().any(|p| p.0.requires_grad);
        let node = if rg { Some(Node { parents, back }) } else { None };
        Self::make(data, shape, rg, node)
    }

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn numel(&self) -> usize {
        self.0.shape.iter().product()
    }
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }
    pub fn data(&self) -> Ref<'_, Vec<f32>> {
        self.0.data.borrow()
    }
    pub fn to_vec(&self) -> Vec<f32> {
        self.0.data.borrow().clone()
    }
    /// The single value of a one-element tensor (e.g. a loss).
    pub fn item(&self) -> f32 {
        assert_eq!(self.numel(), 1, "item() needs a one-element tensor");
        self.0.data.borrow()[0]
    }
    pub fn grad(&self) -> Option<Vec<f32>> {
        self.0.grad.borrow().clone()
    }
    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }
    /// In-place update of the values (used by optimizers). Not recorded.
    pub fn update(&self, f: impl FnOnce(&mut [f32], Option<&[f32]>)) {
        let g = self.0.grad.borrow();
        f(&mut self.0.data.borrow_mut(), g.as_deref());
    }
    /// Same values, new shape (copies; the result stays connected to the graph).
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), self.numel(), "cannot reshape {:?} to {:?}", self.shape(), shape);
        Tensor::from_op(self.to_vec(), shape, vec![self.clone()], Box::new(|g| vec![Some(g.to_vec())]))
    }

    /// Backpropagate from this scalar: fills `.grad()` on every leaf that needs one.
    pub fn backward(&self) {
        assert_eq!(self.numel(), 1, "backward() needs a scalar (one-element) tensor");
        // Iterative post-order DFS -> topological order (parents before children).
        let mut order: Vec<Tensor> = Vec::new();
        let mut seen: HashSet<*const Inner> = HashSet::new();
        let mut stack: Vec<(Tensor, bool)> = vec![(self.clone(), false)];
        while let Some((t, expanded)) = stack.pop() {
            if expanded {
                order.push(t);
                continue;
            }
            if !seen.insert(Rc::as_ptr(&t.0)) {
                continue;
            }
            stack.push((t.clone(), true));
            if let Some(node) = &t.0.node {
                for p in &node.parents {
                    if p.0.requires_grad && !seen.contains(&Rc::as_ptr(&p.0)) {
                        stack.push((p.clone(), false));
                    }
                }
            }
        }
        *self.0.grad.borrow_mut() = Some(vec![1.0]);
        for t in order.iter().rev() {
            let Some(node) = &t.0.node else { continue };
            let g = match t.0.grad.borrow().as_ref() {
                Some(g) => g.clone(),
                None => continue,
            };
            let grads = (node.back)(&g);
            for (p, pg) in node.parents.iter().zip(grads) {
                let Some(pg) = pg else { continue };
                if !p.0.requires_grad {
                    continue;
                }
                let mut slot = p.0.grad.borrow_mut();
                match slot.as_mut() {
                    Some(acc) => acc.iter_mut().zip(&pg).for_each(|(a, b)| *a += b),
                    None => *slot = Some(pg),
                }
            }
            // Intermediate gradients are not needed after use; free them early.
            if t.0.node.is_some() && !Rc::ptr_eq(&t.0, &self.0) {
                *t.0.grad.borrow_mut() = None;
            }
        }
    }
}

/// Small deterministic RNG (xorshift64*) for initialisation and shuffling.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.uniform()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}
