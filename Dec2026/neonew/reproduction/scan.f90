! Fixed-grid experiment for the three profile sets in surfaces.csv.
! Equations and normalization follow GACODE b4933975 (neo_do, neo_transport).
! Nonrotating Fourier projection for three ensembles, with a fixed energy and pitch grid.
! Only the sampled ion fluxes and total parallel current are evaluated.
program scan
  use iso_fortran_env, only: int64, error_unit
  use ieee_arithmetic, only: ieee_is_finite
  use cases
  use neo_globals, only: pi, cderiv, thcyc, error_status, error_message
  use neo_energy_grid
  use neo_allocate_profile, only: profile_sim_alloc
  use neo_equilibrium, only: equil_alloc, equil_do, k_par, d_theta, gradpar_bmag, bmag, v_drift_x, w_theta
  implicit none
  integer, parameter :: nt = 33, ne = 7, last = 17, orders(*) = [1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 17]
  ! k counts harmonics, n counts unknowns per Legendre degree.
  integer :: group, profile, j, order, trial, i, ns, k(0:1), n(0:1)
  integer(int64) :: tic, toc, rate
  real :: basis(nt, nt, 0:1), diff(nt, nt, 0:1), measured(3, 9), ms
  logical :: circular

  call read_cases()
  call set_surface(1, 1, 1)
  call map_interface2global()
  call energy_basis_ints_alloc(1)
  call energy_basis_ints()
  allocate (thcyc(1 - nt:2*nt))
  thcyc = [(1 + modulo(i - 1, nt), i=1 - nt, 2*nt)]
  cderiv = [1, -8, 0, 8, -1]
  call system_clock(count_rate=rate)
  print '(a)', 'group,order,trial,profile,radius_id,particle,energy,current,ms'
  do group = 1, 3
    circular = group < 3
    ns = merge(2, 3, group == 1)
    do j = 1, size(orders)
      order = orders(j)
      call modes(min(order, (nt - 1)/2))
      n = ns*ne*k
      ! Warm one complete profile before the three passes. Rebuild collisions at each point.
      do trial = 0, 3
        do profile = 1, merge(1, 8, trial == 0)
          call system_clock(tic)
          do i = 1, 9
            call set_surface(group, profile, i)
            call map_interface2global()
            call neo_make_profiles()
            if (error_status /= 0) error stop error_message
            call equil_alloc(1)
            call equil_do(1)
            if (error_status /= 0) error stop error_message
            call energy_coll_ints_alloc(1)
            call energy_coll_ints(1)
            if (error_status /= 0) error stop error_message
            call project(measured(:, i))
            call energy_coll_ints_alloc(0)
            call equil_alloc(0)
            call profile_sim_alloc(0)
          end do
          call system_clock(toc)
          if (.not. all(ieee_is_finite(measured))) error stop 'Nonfinite projected output'
          if (trial == 0) cycle
          ms = 1000.0*(toc - tic)/rate
          do i = 1, 9
            print '(5(i0,","),*(es25.16e3,:,","))', group, order, trial, profile, i, measured(:, i), ms
          end do
        end do
      end do
      flush (6)
      write (error_unit, '(a,2i4)') 'Completed group and order ', group, order
    end do
  end do
  deallocate (thcyc)
  call energy_basis_ints_alloc(0)

contains

  subroutine modes(m)
    integer, intent(in) :: m
    integer :: a, h, u, t
    real :: angle(nt)
    angle = [(2*pi*t/nt, t=0, nt - 1)]
    do a = 0, 1
      u = 0
      if (a == 1 .or. .not. circular) then
        u = 1
        basis(:, 1, a) = 1/sqrt(real(nt))
      end if
      do h = 1, m
        if (a == 1 .or. .not. circular) then
          u = u + 1
          basis(:, u, a) = sqrt(2.0/nt)*cos(h*angle)
        end if
        if (a == 0 .or. .not. circular) then
          u = u + 1
          basis(:, u, a) = sqrt(2.0/nt)*sin(h*angle)
        end if
      end do
      k(a) = u
      associate (f => basis(:, :u, a))
        diff(:, :u, a) = cshift(f, -2) - 8*cshift(f, -1) + 8*cshift(f, 1) - cshift(f, 2)
      end associate
    end do
  end subroutine

  subroutine project(result)
    real, intent(out) :: result(3)
    real, allocatable :: d(:, :), low(:, :), up(:, :), joint(:, :), y(:), g2(:), source0(:), source2(:)
    real :: stream(nt, nt, 0:2), mirror(nt, nt, 0:2), test(nt, nt), wb(nt, 2), gauge(nt)
    integer :: l, a, b, r, s, m, h, info, ld
    integer, allocatable :: ipiv(:)
    ld = maxval(n)
    allocate (d(ld, ld), low(ld, ld + 1), up(ld, ld), ipiv(sum(n)))
    allocate (joint(sum(n), sum(n)), y(sum(n)), g2(n(0)), source0(n(0)), source2(n(0)))
    ! The first two bases are for even and odd Legendre degrees. The extra
    ! test basis subtracts the value at node 1 in the two constrained rows.
    do h = 0, 2
      if (h == 2 .and. circular) exit
      a = mod(h, 2)
      b = 1 - a
      r = k(a)
      s = k(b)
      test(:, :r) = basis(:, :r, a)
      if (h == 2) then
        gauge(:r) = matmul(w_theta, basis(:, :r, 0))
        test(:, :r) = test(:, :r) - spread(basis(1, :r, 0), 1, nt)
      end if
      stream(:r, :s, h) = matmul(transpose(test(:, :r)), diff(:, :s, b)*spread(sqrt(2.)*k_par/(12*d_theta), 2, s))
      mirror(:r, :s, h) = matmul(transpose(test(:, :r)), basis(:, :s, b)*spread(sqrt(0.5)*gradpar_bmag/bmag, 2, s))
      if (a == 0) wb(:r, h/2 + 1) = matmul(v_drift_x, test(:, :r))
    end do
    ! Only degrees zero and two are driven.
    call drive(0, wb, source0)
    call drive(2, wb, source2)
    call diagonal(last, d, gauge)
    ! Block elimination stops at degree two. Save its particular solution and
    ! coupling to degree one, then recover the three moments used in the plots.
    do l = last, 2, -1
      a = mod(l, 2)
      b = 1 - a
      r = n(a)
      s = n(b)
      call streaming_block(l, -1, low, stream, mirror)
      m = s
      if (l == 2) then
        m = s + 1
        low(:r, m) = source2
      end if
      call dgesv(r, m, d, ld, ipiv, low, ld, info)
      if (info /= 0) error stop 'Pitch block failed'
      call streaming_block(l - 1, 1, up, stream, mirror)
      call diagonal(l - 1, d, gauge)
      call dgemm('N', 'N', s, s, r, -1.0, up, ld, low, ld, 1.0, d, ld)
    end do
    r = n(0)
    s = n(1)
    y(:r) = source0
    y(r + 1:) = -matmul(up(:s, :r), low(:r, s + 1))
    call diagonal(0, joint(:r, :r), gauge)
    call streaming_block(0, 1, joint(:r, r + 1:), stream, mirror)
    call streaming_block(1, -1, joint(r + 1:, :r), stream, mirror)
    joint(r + 1:, r + 1:) = d(:s, :s)
    call dgesv(r + s, 1, joint, r + s, ipiv, y, r + s, info)
    if (info /= 0) error stop 'Constrained system failed'
    g2 = low(:r, s + 1) - matmul(low(:r, :s), y(r + 1:))
    call moments(y(:r), y(r + 1:), g2, result)
  end subroutine

  subroutine diagonal(l, d, gauge)
    integer, intent(in) :: l
    real, intent(out) :: d(:, :)
    real, intent(in) :: gauge(nt)
    integer :: row, col, s, t, e, f, h, u
    real :: c
    h = k(mod(l, 2))
    d(:ns*ne*h, :ns*ne*h) = 0
    do t = 1, ns
      do s = 1, ns
        if (t /= s .and. l > max(2, order)) cycle
        do f = 0, ne - 1
          col = ((t - 1)*ne + f)*h
          do e = 0, ne - 1
            row = ((s - 1)*ne + e)*h
            c = -emat_coll_field(s, t, e, f, l)
            if (s == t) c = c - sum(emat_coll_test(s, :, e, f, l))
            do u = 1, h
              d(row + u, col + u) = c
            end do
            if (l == 0 .and. e < 2 .and. .not. circular) then
              d(row + 1:row + h, col + 1) = d(row + 1:row + h, col + 1) - c*basis(1, :h, 0)/basis(1, 1, 0)
              d(row + 1, col + 1) = 0
              if (t == s .and. f == e) d(row + 1, col + 1:col + h) = gauge(:h)
            end if
          end do
        end do
      end do
    end do
  end subroutine

  subroutine streaming_block(l, step, x, stream, mirror)
    use neo_globals, only: vth
    integer, intent(in) :: l, step
    real, intent(out) :: x(:, :)
    real, intent(in) :: stream(nt, nt, 0:2), mirror(nt, nt, 0:2)
    integer :: a, h, w, s, e, f, row, col, side
    real :: alpha, beta, angular(nt, nt)
    a = mod(l, 2)
    h = k(a)
    w = k(1 - a)
    side = merge(2, 1, step > 0)
    alpha = merge((l + 1.)/(2*l + 3), l/(2*l - 1.), step > 0)
    beta = merge(-l - 2, l - 1, step > 0)
    x(:h*ne*ns, :w*ne*ns) = 0
    do e = 0, ne - 1
      a = mod(l, 2)
      if (l == 0 .and. e < 2 .and. .not. circular) a = 2
      angular(:h, :w) = stream(:h, :w, a) + beta*mirror(:h, :w, a)
      do s = 1, ns
        row = ((s - 1)*ne + e)*h
        do f = 0, ne - 1
          col = ((s - 1)*ne + f)*w
          x(row + 1:row + h, col + 1:col + w) = vth(s, 1)*alpha*emat_e05(e, f, l, side)*angular(:h, :w)
        end do
      end do
    end do
  end subroutine

  subroutine drive(l, wb, src)
    use neo_globals, only: z, temp, dlnndr, dlntdr, dphi0dr
    integer, intent(in) :: l
    real, intent(in) :: wb(nt, 2)
    real, intent(out) :: src(:)
    real :: force, coeff
    integer :: s, e, row, h, u
    h = k(0)
    do s = 1, ns
      force = -dlnndr(s, 1) + 1.5*dlntdr(s, 1) + z(s)*dphi0dr(1)/temp(s, 1)
      do e = 0, ne - 1
        u = merge(2, 1, l == 0 .and. e < 2 .and. .not. circular)
        row = ((s - 1)*ne + e)*h
        coeff = evec_e1(e, l)*force - evec_e2(e, l)*dlntdr(s, 1)
        src(row + 1:row + h) = -merge(4./3, 2./3, l == 0)*temp(s, 1)/z(s)*coeff*wb(:h, u)
      end do
    end do
  end subroutine

  subroutine moments(g0, g1, g2, result)
    use neo_globals, only: z, temp, dens, vth
    real, intent(in) :: g0(:), g1(:), g2(:)
    real, intent(out) :: result(3)
    integer :: s, e, row, h
    real :: weight(nt), amp, fac
    result = 0
    h = k(1)
    weight(:h) = matmul(w_theta*bmag, basis(:, :h, 1))
    do s = 1, ns
      fac = 4*dens(s, 1)*z(s)*vth(s, 1)*sqrt(2.)/(3*sqrt(pi))
      do e = 0, ne - 1
        row = ((s - 1)*ne + e)*h
        result(3) = result(3) + fac*evec_e05(e, 1)*dot_product(weight(:h), g1(row + 1:row + h))
      end do
    end do
    s = ion(group)
    h = k(0)
    weight(:h) = matmul(w_theta*v_drift_x, basis(:, :h, 0))
    fac = 4*dens(s, 1)*temp(s, 1)/(sqrt(pi)*z(s))
    do e = 0, ne - 1
      row = ((s - 1)*ne + e)*h
      amp = fac*4./3*dot_product(weight(:h), g0(row + 1:row + h))
      result(:2) = result(:2) + amp*[evec_e1(e, 0), temp(s, 1)*evec_e2(e, 0)]
      amp = fac*2./15*dot_product(weight(:h), g2(row + 1:row + h))
      result(:2) = result(:2) + amp*[evec_e1(e, 2), temp(s, 1)*evec_e2(e, 2)]
    end do
  end subroutine
end program
