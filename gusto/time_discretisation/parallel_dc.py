"""
Objects for discretising time derivatives using time-parallel Deferred Correction
Methods.

This module inherits from the serial SDC and RIDC classes, and implements the
parallelisation of the SDC and RIDC methods using MPI.

SDC parallelises across the quadrature nodes by using diagonal QDelta matrices,
while RIDC parallelises across the correction iterations by using a reduced stencil
and pipelining.
"""

import os
import numpy as np
from firedrake import (
    Function, NonlinearVariationalProblem, NonlinearVariationalSolver, Constant,
    inner, dx, assemble, TestFunction, Cofunction
)
import time
from functools import cached_property
from gusto.time_discretisation.time_discretisation import wrapper_apply
from qmat import genQDeltaCoeffs
from gusto.time_discretisation.deferred_correction import SDC, RIDC
from gusto.core.logging import logger
from gusto.solvers.solver_presets import hybridised_solver_parameters

__all__ = ["Parallel_RIDC", "Parallel_SDC"]


import resource
from mpi4py import MPI
import numpy as np


def _owned(f, mode="ro"):
    """Tuple of owned-dof arrays of a Function/Cofunction (one per mixed component)."""
    arrs = f.dat.data_ro if mode == "ro" else f.dat.data_wo
    return arrs if isinstance(arrs, tuple) else (arrs,)


def _flat(f):
    """Owned dofs of all components as one flat float64 array (a copy)."""
    return np.concatenate([a.ravel() for a in _owned(f)])


def _write_flat(f, flat):
    """Write a flat array (layout of _flat) into the owned dofs of f."""
    off = 0
    for a in _owned(f, "wo"):
        a[...] = flat[off:off + a.size].reshape(a.shape)
        off += a.size

class Parallel_RIDC(RIDC):
    """Class for Parallel Revisionist Integral Deferred Correction schemes."""

    def __init__(self, base_scheme, domain, M, K, J, output_freq, flush_freq=None, field_name=None,
                 linear_solver_parameters=None, nonlinear_solver_parameters=None,
                 limiter=None, communicator=None, imex=True, snes_rtol=1e-5, snes_atol=1e-4):
        """
        Initialise RIDC object
        Args:
            base_scheme (:class:`TimeDiscretisation`): Base time stepping scheme to get first guess of solution on
                quadrature nodes.
            domain (:class:`Domain`): the model's domain object, containing the
                mesh and the compatible function spaces.
            M (int): Number of subintervals
            K (int): Max number of correction interations
            J (int): Number of intervals
            output_freq (int): Frequency at which output is done
            flush_freq (int): Frequency at which to flush the pipeline
            field_name (str, optional): name of the field to be evolved.
                Defaults to None.
            linear_solver_parameters (dict, optional): dictionary of parameters to
                pass to the underlying linear solver. Defaults to None.
            nonlinear_solver_parameters (dict, optional): dictionary of parameters to
                pass to the underlying nonlinear solver. Defaults to None.
            limiter (:class:`Limiter` object, optional): a limiter to apply to
                the evolving field to enforce monotonicity. Defaults to None.
            communicator (MPI communicator, optional): communicator for parallel execution. Defaults to None.
            imex (bool, optional): Whether to use an IMEX scheme. Defaults to True.
            snes_rtol (float, optional): Relative tolerance for the SNES solver. Defaults to 1e-5.
            snes_atol (float, optional): Absolute tolerance for the SNES solver. Defaults to 1e-4.
        """

        super(Parallel_RIDC, self).__init__(base_scheme, domain, M, K, field_name,
                                            linear_solver_parameters, nonlinear_solver_parameters,
                                            limiter, reduced=True, imex=imex, snes_rtol=snes_rtol, snes_atol=snes_atol)
        self.comm = communicator
        self.TAG_EXCHANGE_FIELD = 11  # Tag for sending nodal fields (Firedrake Functions)
        self.TAG_EXCHANGE_SOURCE = self.TAG_EXCHANGE_FIELD + J  # Tag for sending nodal source fields (Firedrake Functions)
        self.TAG_FLUSH_PIPE = self.TAG_EXCHANGE_SOURCE + J  # Tag for flushing pipe and restarting
        self.TAG_FINAL_OUT = self.TAG_FLUSH_PIPE + J  # Tag for the final broadcast and output
        self.TAG_END_INTERVAL = self.TAG_FINAL_OUT + J  # Tag for telling the rank above you that you have ended interval j

        if flush_freq is None:
            self.flush_freq = 1
        else:
            self.flush_freq = flush_freq

        self.J = J
        self.step = 1
        self.output_freq = output_freq

        

        if self.flush_freq == 0 or (self.flush_freq != 0 and self.output_freq % self.flush_freq != 0):
            logger.warn("Output on all parallel in time ranks will not be the same until end of run!")

        # Checks for parallel RIDC
        if self.comm is None:
            raise ValueError("No communicator provided. Please provide a valid MPI communicator.")
        if self.comm.ensemble_comm.size != self.K + 1:
            raise ValueError("Number of ranks must be equal to K+1 for Parallel RIDC.")
        if self.M < self.K*(self.K+1)//2:
            raise ValueError("Number of subintervals M must be greater than K*(K+1)/2 for Parallel RIDC.")

    def setup(self, equation, apply_bcs=True, *active_labels):
        """
        Set up the RIDC time discretisation based on the equation.

        Args:
            equation (:class:`PrognosticEquation`): the model's equation.
            apply_bcs (bool, optional): whether to apply the equation's boundary
                conditions. Defaults to True.
            *active_labels (:class:`Label`): labels indicating which terms of
                the equation to include.
        """
        super(Parallel_RIDC, self).setup(equation, apply_bcs, *active_labels)

        self.Uk_mp1 = Function(self.W)
        self.Uk_m = Function(self.W)
        self.Ukp1_m = Function(self.W)
        self.U_send = [Function(self.W) for _ in range(self.M+1)]
        self.Uprev = Function(self.W)

    @wrapper_apply
    def apply(self, x_out, x_in):
        # Set up varibles on this rank
        x_out.assign(x_in)
        self.kval = self.comm.ensemble_comm.rank
        self.Un.assign(x_in)
        self.Unodes[0].assign(self.Un)
        # Loop through quadrature nodes and solve
        if (self.flush_freq > 0 and (self.step -1) % self.flush_freq == 0):
            # After a flush, predictor and corrector start from same point
            self.Unodes[0].assign(x_in)
        else:
            # No flush - predictor should be last timestep's pipeline value
            self.Unodes[0].assign(self.Uprev)
        self.Unodes1[0].assign(x_in)
        # for evaluate in self.evaluate_source:
        #     evaluate(self.Unodes[0], self.base.dt, x_out=self.source_Uk[0])
        self.Uin.assign(self.Unodes[0])
        self.solver_rhs.solve()
        self.fUnodes[0].assign(self.Urhs)

        # On first communicator, we do the predictor step
        if (self.comm.ensemble_comm.rank == 0):
            # Base timestepper
            for m in range(self.M):
                self.base.dt = float(self.dt)
                self.base.apply(self.Unodes[m+1], self.Unodes[m])
                # for evaluate in self.evaluate_source:
                #     evaluate(self.Unodes[m+1], self.base.dt, x_out=self.source_Uk[m+1])

                # Send base guess to k+1 correction
                self.U_send[m+1].assign(self.Unodes[m+1])
                self.comm.isend(self.U_send[m+1], dest=self.kval+1, tag=self.TAG_EXCHANGE_FIELD + self.step + (m+1)*100)
                # self.comm.send(self.source_Uk[m+1], dest=self.kval+1, tag=self.TAG_EXCHANGE_SOURCE + self.step)
        else:
            for m in range(1, self.kval + 1):
                # Receive and evaluate the stencil of guesses we need to correct
                self.comm.recv(self.U_send[m], source=self.kval-1, tag=self.TAG_EXCHANGE_FIELD + self.step + (m)*100)
                self.Unodes[m].assign(self.U_send[m])
                # self.comm.recv(self.source_Uk[m], source=self.kval-1, tag=self.TAG_EXCHANGE_SOURCE + self.step)
                self.Uin.assign(self.Unodes[m])
                # for evaluate in self.evaluate_source:
                #     evaluate(self.Uin, self.base.dt, x_out=self.source_in)
                self.solver_rhs.solve()
                self.fUnodes[m].assign(self.Urhs)
            for m in range(0, self.kval):
                # Set S matrix
                self.Q_.assign(self.compute_quad(self.Q[self.kval-1], self.fUnodes, m+1))

                # Set initial guess for solver, and pick correct solver
                self.U_start.assign(self.Unodes1[m])
                self.Ukp1_m.assign(self.Unodes1[m])
                self.Uk_mp1.assign(self.Unodes[m+1])
                self.Uk_m.assign(self.Unodes[m])
                self.source_Ukp1_m.assign(self.source_Ukp1[m])
                self.source_Uk_m.assign(self.source_Uk[m])
                self.U_DC.assign(self.Unodes[m+1])

                # Compute
                # y_m^(k+1) = y_(m-1)^(k+1) + dt*(F(y_(m)^(k+1)) - F(y_(m)^k)
                #             + S(y_(m-1)^(k+1)) - S(y_(m-1)^k))
                #             + sum(j=1,M) s_mj*(F+S)(y_j^k)
                self.solver.solve()
                self.total_ksp_its += self.solver.snes.getLinearSolveIterations()
                self.total_snes_its += self.solver.snes.getIterationNumber()
                self.solver_call_count += 1
                self.Unodes1[m+1].assign(self.U_DC)

                # Evaluate source terms
                for evaluate in self.evaluate_source:
                    evaluate(self.Unodes1[m+1], self.base.dt, x_out=self.source_Ukp1[m+1])

                # Apply limiter if required
                if self.limiter is not None:
                    self.limiter.apply(self.Unodes1[m+1])
                # Send our updated value to next communicator
                if self.kval < self.K:
                    self.U_send[m+1].assign(self.Unodes1[m+1])
                    self.comm.isend(self.U_send[m+1], dest=self.kval+1, tag=self.TAG_EXCHANGE_FIELD + self.step + (m+1)*100)
                    #self.comm.isend(self.source_Ukp1[m+1], dest=self.kval+1, tag=self.TAG_EXCHANGE_SOURCE + self.step)

            for m in range(self.kval, self.M):
                # Receive the guess we need to correct and evaluate the rhs
                self.comm.recv(self.U_send[m+1], source=self.kval-1, tag=self.TAG_EXCHANGE_FIELD + self.step + (m+1)*100)
                self.Unodes[m+1].assign(self.U_send[m+1])
                #self.comm.recv(self.source_Uk[m+1], source=self.kval-1, tag=self.TAG_EXCHANGE_SOURCE + self.step)
                self.Uin.assign(self.Unodes[m+1])
                # for evaluate in self.evaluate_source:
                #     evaluate(self.Uin, self.base.dt, x_out=self.source_in)
                self.solver_rhs.solve()
                self.fUnodes[m+1].assign(self.Urhs)

                # Set S matrix
                self.Q_.assign(self.compute_quad_final(self.Q[self.kval-1], self.fUnodes, m+1))

                # Set initial guess for solver, and pick correct solver
                self.U_start.assign(self.Unodes1[m])
                self.Ukp1_m.assign(self.Unodes1[m])
                self.Uk_mp1.assign(self.Unodes[m+1])
                self.Uk_m.assign(self.Unodes[m])
                self.source_Ukp1_m.assign(self.source_Ukp1[m])
                self.source_Uk_m.assign(self.source_Uk[m])
                self.U_DC.assign(self.Unodes[m+1])

                # y_m^(k+1) = y_(m-1)^(k+1) + dt*(F(y_(m)^(k+1)) - F(y_(m)^k)
                #             + S(y_(m-1)^(k+1)) - S(y_(m-1)^k))
                #             + sum(j=1,M) s_mj*(F+S)(y^k)
                self.solver.solve()
                self.total_ksp_its += self.solver.snes.getLinearSolveIterations()
                self.total_snes_its += self.solver.snes.getIterationNumber()
                self.solver_call_count += 1
                self.Unodes1[m+1].assign(self.U_DC)

                # # Evaluate source terms
                # for evaluate in self.evaluate_source:
                #     evaluate(self.Unodes1[m+1], self.base.dt, x_out=self.source_Ukp1[m+1])

                # Apply limiter if required
                if self.limiter is not None:
                    self.limiter.apply(self.Unodes1[m+1])

                # Send our updated value to next communicator
                if self.kval < self.K:
                    self.U_send[m+1].assign(self.Unodes1[m+1])
                    self.comm.isend(self.U_send[m+1], dest=self.kval+1, tag=self.TAG_EXCHANGE_FIELD + self.step + (m+1)*100)
                    self.comm.isend(self.source_Ukp1[m+1], dest=self.kval+1, tag=self.TAG_EXCHANGE_SOURCE + self.step)

        if (self.flush_freq > 0 and self.step % self.flush_freq == 0) or self.step == self.J:
            # Flush the pipe to ensure all ranks have the same data
            if (self.kval == self.K):
                x_out.assign(self.Unodes1[-1])
                for i in range(self.K):
                    self.comm.isend(x_out, dest=i, tag=self.TAG_FLUSH_PIPE + self.step)
            else:
                self.comm.recv(x_out, source=self.K, tag=self.TAG_FLUSH_PIPE + self.step)
        else:
            if self.kval == 0:
                x_out.assign(self.Unodes[-1])
            else:
                x_out.assign(self.Unodes1[-1])

        self.Uprev.assign(self.Unodes[-1])

        self.step += 1


class Parallel_SDC(SDC):
    """Class for Spectral Deferred Correction schemes."""

    def __init__(self, base_scheme, domain, M, maxk, quad_type, node_type, qdelta_imp, qdelta_exp,
                 field_name=None,
                 linear_solver_parameters=None, nonlinear_solver_parameters=None, final_update=True,
                 limiter=None, options=None, initial_guess="base", communicator=None,
                 use_anderson=False, m_aa=2,
                 imex=True, sweep_tols=None, nonlinear=True):

        """
        Initialise SDC object
        Args:
            base_scheme (:class:`TimeDiscretisation`): Base time stepping scheme to get first guess of solution on
                quadrature nodes.
            domain (:class:`Domain`): the model's domain object, containing the
                mesh and the compatible function spaces.
            M (int): Number of quadrature nodes to compute spectral integration over
            maxk (int): Max number of correction interations
            quad_type (str): Type of quadrature to be used. Options are
                GAUSS, RADAU-LEFT, RADAU-RIGHT and LOBATTO
            node_type (str): Node type to be used. Options are
                EQUID, LEGENDRE, CHEBY-1, CHEBY-2, CHEBY-3 and CHEBY-4
            qdelta_imp (str): Implicit Qdelta matrix to be used. Options are
                BE, LU, TRAP, EXACT, PIC, OPT, WEIRD, MIN-SR-NS, MIN-SR-S
            qdelta_exp (str): Explicit Qdelta matrix to be used. Options are
                FE, EXACT, PIC
            field_name (str, optional): name of the field to be evolved.
                Defaults to None.
            linear_solver_parameters (dict, optional): dictionary of parameters to
                pass to the underlying linear solver. Defaults to None.
            nonlinear_solver_parameters (dict, optional): dictionary of parameters to
                pass to the underlying nonlinear solver. Defaults to None.
            final_update (bool, optional): Whether to compute final update, or just take last
                quadrature value. Defaults to True
            limiter (:class:`Limiter` object, optional): a limiter to apply to
                the evolving field to enforce monotonicity. Defaults to None.
            initial_guess (str, optional): Initial guess to be base timestepper, or copy
            communicator (MPI communicator, optional): communicator for parallel execution. Defaults to None.
            use_anderson (bool, optional): Whether to accelerate the sweep iteration using
                Anderson mixing (Walker & Ni, 2011, "Type-II"). This is a Qdelta-agnostic,
                opt-in post-processing step applied on top of the unchanged SDC sweep update.
                Defaults to False.
            m_aa (int, optional): Anderson mixing history window size. Should be kept small
                and fixed (2-3 is typical); if `m_aa >= maxk` the history is never evicted
                and the iteration converges to the fully-converged collocation solution,
                independent of qdelta_imp/qdelta_exp. Only used if `use_anderson` is True.
                Defaults to 2.
            imex (bool, optional): Whether to use an IMEX scheme. Defaults to False.
            sweep_tols (list of float, optional): Tolerances for each sweep. Defaults to None.
            nonlinear (bool, optional): Whether the underlying problem is nonlinear. Defaults to True.
        """
        super().__init__(base_scheme, domain, M, maxk, quad_type, node_type, qdelta_imp, qdelta_exp,
                         formulation="Z2N", field_name=field_name,
                         linear_solver_parameters=linear_solver_parameters, nonlinear_solver_parameters=nonlinear_solver_parameters,
                         final_update=final_update,
                         limiter=limiter, initial_guess=initial_guess, imex=imex, sweep_tols=sweep_tols, nonlinear=nonlinear)
        self.comm = communicator
        self.alpha = Constant(0.0)  # Initial value, will be updated in solver setup
        # Checks for parallel SDC
        if self.comm is None:
            raise ValueError("No communicator provided. Please provide a valid MPI communicator.")
        if self.comm.ensemble_comm.size != self.M:
            raise ValueError("Number of ranks must be equal to the number of nodes M for Parallel SDC.")

        # Anderson mixing options
        self.use_anderson = use_anderson
        self.m_aa = m_aa
        self._MR_hist = []

        if self.use_anderson:
            if self.m_aa < 1:
                raise ValueError("m_aa (Anderson mixing window) must be at least 1.")
            if self.m_aa >= self.maxk:
                logger.warn("m_aa >= maxk: Anderson mixing history will never be evicted, so "
                            "the SDC iteration will converge towards the fully-converged "
                            "collocation solution, independent of qdelta_imp/qdelta_exp.")
        self._G_hist = []
        self._R_hist = []

    def setup(self, equation, apply_bcs=True, *active_labels):
        """
        Set up the SDC time discretisation based on the equation.

        Args:
            equation (:class:`PrognosticEquation`): the model's equation.
            apply_bcs (bool, optional): whether to apply the equation's boundary
                conditions. Defaults to True.
            *active_labels (:class:`Label`): labels indicating which terms of
                the equation are active. Defaults to all terms.
        """
        super(Parallel_SDC, self).setup(equation, apply_bcs, *active_labels)
        self._quad_buf = Function(self.W)
        if (self.use_anderson):
            self._aa_r = Function(self.W)
            self._aa_Mr = Cofunction(self.W.dual())
            self._aa_form = inner(self._aa_r, TestFunction(self.W))*dx
            self._aa_unew = Function(self.W)

    def compute_quad(self):
        """
        Computes integration of F(y) on quadrature nodes
        """
        rank = self.comm.ensemble_comm.rank
        x = self._quad_buf
        for j in range(self.M):
            x.assign(float(self.Q[j, rank])*self.fUnodes[rank])
            self.comm.reduce(x, self.quad[j], root=j)

    def compute_quad_final(self):
        """
        Computes final integration of F(y) on quadrature nodes
        """
        rank = self.comm.ensemble_comm.rank
        x = self._quad_buf
        x.assign(float(self.Qfin[rank])*self.fUnodes[rank])
        self.comm.allreduce(x, self.quad_final)


    def _anderson_mix(self, Gu, k):
        """
        Anderson mixing algorithm using numpy on owned dofs

        Args:
            Gu (:class:`Function`): raw sweep output G(u) for this rank's node.
            k (int): current sweep number (1-based).

        Returns:
            :class:`Function`: iterate to use as the start of the next sweep.
        """
        rank = self.comm.ensemble_comm.rank

        # r = G(u) - u and its mass-weighted counterpart M r (one assemble)
        self._aa_r.assign(Gu - self.Unodes[rank+1])
        assemble(self._aa_form, tensor=self._aa_Mr)
        r = _flat(self._aa_r)
        Mr = _flat(self._aa_Mr)

        self._G_hist.append(_flat(Gu))
        self._R_hist.append(r)
        self._MR_hist.append(Mr)
        if len(self._G_hist) > self.m_aa:
            self._G_hist.pop(0)
            self._R_hist.pop(0)
            self._MR_hist.pop(0)

        mm = len(self._R_hist)

        G = np.asarray(self._G_hist)       # (mm, n)
        R = np.asarray(self._R_hist)
        MR = np.asarray(self._MR_hist)
        dF = R[1:] - R[:-1]                # (mm-1, n)
        MdF = MR[1:] - MR[:-1]

        nn = (mm-1)*(mm-1)
        nd = (len(self._diag_off) - 1) if self._diag else 0
        local = np.empty(nn + (mm-1) + nd)
        local[:nn] = (dF @ MdF.T).ravel()      # local part of dF^T M dF
        local[nn:nn+mm-1] = dF @ MR[-1]        # local part of dF^T M f_last

        self.comm.global_comm.Allreduce(MPI.IN_PLACE, local, op=MPI.SUM)
        Gram = local[:nn].reshape(mm-1, mm-1)
        Gram = 0.5*(Gram + Gram.T)
        rhs = local[nn:nn+mm-1].copy()
        res2 = local[nn+mm-1:].copy() if self._diag else None

        cond = np.linalg.cond(Gram)
        # Every rank holds identical Gram/rhs, so every rank branches identically
        try:
            if cond > 1e12:
                raise np.linalg.LinAlgError("Anderson Gram matrix is ill-conditioned")
            gamma = np.linalg.solve(Gram, rhs)
        except np.linalg.LinAlgError:
            logger.warn("Anderson mixing: Gram matrix singular or ill-conditioned, "
                        "skipping mixing for this sweep.")
            return Gu

        # u_new = G_last - sum_i gamma_i (G_{i+1} - G_i) = sum_k c_k G_k
        c = np.zeros(mm)
        c[-1] = 1.0
        for i, g in enumerate(gamma):
            c[i+1] -= g
            c[i] += g
        _write_flat(self._aa_unew, c @ G)
        return self._aa_unew

    @cached_property
    def solver(self):
        """Set up the solver for this rank's quadrature node."""
        import os
        m = self.comm.ensemble_comm.rank
        # setup solver using residual defined in derived class
        self.alpha.assign(self.Qdelta_imp[m, m]/float(self.dt_coarse))
        QD_imp = genQDeltaCoeffs(
                    self.qdelta_imp_type,
                    form=self.formulation,
                    nodes=self.nodes/float(self.dt_coarse),
                    Q=self.Q/float(self.dt_coarse),
                    nNodes=self.M,
                    nodeType=self.node_type,
                    quadType=self.quad_type
                )
        alpha = QD_imp[m, m]
        if self.comm.comm.rank == 0:
            print(f"[alpha] ensemble member {m}: PC alpha = {alpha!r}", flush=True)
        if self.nonlinear_solver_parameters is None:
            self.nonlinear_solver_parameters, self.appctx = hybridised_solver_parameters(self.equation, self.equation.field_names, alpha=alpha, tau_values=None, nonlinear=self.nonlinear, imex=self.imex)
        else:
            self.appctx = None
        problem = NonlinearVariationalProblem(self.res(m), self.U_DC, bcs=self.bcs)
        solver_name = self.field_name+self.__class__.__name__ + "%s" % (m)
        solver = NonlinearVariationalSolver(problem, solver_parameters=self.nonlinear_solver_parameters, appctx=self.appctx, options_prefix=solver_name)
        return solver
    
    @cached_property
    def solvers(self):
        """Set up a list of solvers for each problem at a node m."""
        solvers = []
        for k in range(1, self.maxk+1):
            # Recompute Implicit Q_delta matrix for each iteration k
            Qdelta_imp_k = float(self.dt_coarse)*genQDeltaCoeffs(
                self.qdelta_imp_type,
                form=self.formulation,
                nodes=self.nodes,
                Q=self.Q,
                nNodes=self.M,
                nodeType=self.node_type,
                quadType=self.quad_type,
                k=k
            )
            alpha_k = Qdelta_imp_k[self.comm.ensemble_comm.rank, self.comm.ensemble_comm.rank]/float(self.dt_coarse)
            if self.nonlinear_solver_parameters is not None:
                nonlinear_solver_parameters_k, appctx_k = hybridised_solver_parameters(self.equation, self.equation.field_names, alpha=alpha_k, tau_values=None, nonlinear=self.nonlinear, imex=self.imex)
            else:
                nonlinear_solver_parameters_k = None
                appctx_k = None
            problem_k = NonlinearVariationalProblem(self.res(self.comm.ensemble_comm.rank), self.U_DC, bcs=self.bcs)
            solver_name_k = self.field_name+self.__class__.__name__ + "%s_k%s" % (self.comm.ensemble_comm.rank, k)
            solver_k = NonlinearVariationalSolver(problem_k, solver_parameters=nonlinear_solver_parameters_k, appctx=appctx_k, options_prefix=solver_name_k)
            solvers.append(solver_k)
        return solvers

    @wrapper_apply
    def apply(self, x_out, x_in):

        self.Un.assign(x_in)
        self.U_start.assign(self.Un)
        # Per-sweep solvers are only needed for MIN-SR-FLEX
        solver_list = self.solvers if self.qdelta_imp_type == "MIN-SR-FLEX" else None

        # Compute initial guess on quadrature nodes with low-order
        # base timestepper
        self.Unodes[0].assign(self.Un)
        if (self.base_flag):
            for m in range(self.M):
                self.base.dt = float(self.dtau[m])
                self.base.apply(self.Unodes[m+1], self.Unodes[m])
        else:
            for m in range(self.M):
                self.Unodes[m+1].assign(self.Un)
        for m in range(self.M+1):
            for evaluate in self.evaluate_source:
                evaluate(self.Unodes[m], self.base.dt, x_out=self.source_Uk[m])

        # Reset Anderson mixing history for this time step
        if self.use_anderson:
            self._G_hist = []
            self._R_hist = []
            self._MR_hist = []

        # Iterate through correction sweeps
        k = 0
        while k < self.maxk:
            k += 1

            if self.qdelta_imp_type == "MIN-SR-FLEX":
                # Recompute Implicit Q_delta matrix for each iteration k
                self.Qdelta_imp = float(self.dt_coarse)*genQDeltaCoeffs(
                    self.qdelta_imp_type,
                    form=self.formulation,
                    nodes=self.nodes,
                    Q=self.Q,
                    nNodes=self.M,
                    nodeType=self.node_type,
                    quadType=self.quad_type,
                    k=k
                )
                self.alpha.assign(self.Qdelta_imp[self.comm.ensemble_comm.rank, self.comm.ensemble_comm.rank]/float(self.dt_coarse))
                solver = solver_list[k-1]

            # Z2N: sum(j=1,M) (q_mj*F(y_m^k) + q_mj*S(y_m^k))
            self.Uin.assign(self.Unodes[self.comm.ensemble_comm.rank+1])
            for evaluate in self.evaluate_source:
                evaluate(self.Uin, self.base.dt, x_out=self.source_in)
            self.solver_rhs.solve()
            self.fUnodes[self.comm.ensemble_comm.rank].assign(self.Urhs)

            self.compute_quad()

            self.Unodes1[0].assign(self.Unodes[0])
            for evaluate in self.evaluate_source:
                evaluate(self.Unodes[0], self.base.dt, x_out=self.source_Uk[0])

            # Set Q matrix contribution for this node
            self.Q_.assign(self.quad[self.comm.ensemble_comm.rank])

            # Set initial guess for solver
            self.U_DC.assign(self.Unodes[self.comm.ensemble_comm.rank+1])
            if self.sweep_tols is not None:
                tol = self.sweep_tols[k-1]
                self.solver.snes.ksp.setTolerances(
                    atol=tol["ksp_atol"],
                    rtol=tol["ksp_rtol"]
                )
                self.solver.snes.setTolerances(
                    atol=tol["snes_atol"],
                    rtol=tol["snes_rtol"]
                )

            self.solver.solve()
            self.total_snes_its += self.solver.snes.getIterationNumber()
            self.total_ksp_its += self.solver.snes.getLinearSolveIterations()
            self.solver_call_count += 1
            self.Unodes1[self.comm.ensemble_comm.rank+1].assign(self.U_DC)

            # Evaluate source terms
            for evaluate in self.evaluate_source:
                evaluate(self.Unodes1[self.comm.ensemble_comm.rank+1], self.base.dt, x_out=self.source_Ukp1[self.comm.ensemble_comm.rank+1])

            # Apply limiter if required
            if self.limiter is not None:
                self.limiter.apply(self.Unodes1[self.comm.ensemble_comm.rank+1])

            if self.use_anderson:
                t0 = time.perf_counter()
                u_new = self._anderson_mix(self.Unodes1[self.comm.ensemble_comm.rank+1], k)
                self.Unodes[self.comm.ensemble_comm.rank+1].assign(u_new)
                if self.limiter is not None:
                    self.limiter.apply(self.Unodes[self.comm.ensemble_comm.rank+1])
                for evaluate in self.evaluate_source:
                    evaluate(self.Unodes[self.comm.ensemble_comm.rank+1], self.base.dt,
                             x_out=self.source_Uk[self.comm.ensemble_comm.rank+1])
            else:
                self.Unodes[self.comm.ensemble_comm.rank+1].assign(self.Unodes1[self.comm.ensemble_comm.rank+1])
                self.source_Uk[self.comm.ensemble_comm.rank+1].assign(self.source_Ukp1[self.comm.ensemble_comm.rank+1])

        if self.maxk > 0:
            if self.final_update:
                self.Uin.assign(self.Unodes[self.comm.ensemble_comm.rank+1])
                self.source_in.assign(self.source_Uk[self.comm.ensemble_comm.rank+1])
                self.solver_rhs.solve()
                self.fUnodes[self.comm.ensemble_comm.rank].assign(self.Urhs)
                self.compute_quad_final()
                # y_(n+1) = y_n + sum(j=1,M) q_j*F(y_j)
                if self.comm.ensemble_comm.rank == self.M-1:
                    self.U_fin.assign(self.Unodes[-1])
                self.comm.bcast(self.U_fin, self.M-1)
                self.solver_fin.solve()
                if self.limiter is not None:
                    self.limiter.apply(self.U_fin)
                x_out.assign(self.U_fin)
            else:
                if self.comm.ensemble_comm.rank == self.M-1:
                    x_out.assign(self.Unodes[-1])
                self.comm.bcast(x_out, self.M-1)
        else:
            if self.comm.ensemble_comm.rank == self.M-1:
                x_out.assign(self.Unodes[-1])
            self.comm.bcast(x_out, self.M-1)
