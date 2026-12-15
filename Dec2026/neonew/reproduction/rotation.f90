! DIII-D 141459, 3.890 s. The rotating operator, gyroviscosity and transport
! integrals come from the external GACODE tree. Only the linear solve changes.
module reg19_projection
  use neo_sparse_solve, only: native => SOLVE_sparse
  use neo_globals, only: is_indx, ie_indx, ix_indx, it_indx, pi
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: SOLVE_sparse, order, low, high, residual
  integer :: order, low, high
  real :: residual

contains

  ! At b4933975 neo_do passes g twice. Read and update it through one argument.
  subroutine SOLVE_sparse(nz, ir, jc, v, capacity, rows, rhs, solution)
    integer, intent(in) :: nz, ir(:), jc(:), capacity, rows
    real, intent(in) :: v(:), rhs(:)
    real, intent(inout) :: solution(:)
    real :: b(rows), defect(rows)
    integer :: k
    if (rows /= 3*7*18*33) error stop 'Expected reg19 grid'
    if (size(rhs)/=rows .or. size(solution)/=rows) error stop 'Unexpected NEO vectors'
    b = solution
    if (order == 0) then
      call native(nz, ir, jc, v, capacity, rows, b, solution)
      defect = -b
      do k=1,nz
        defect(ir(k)) = defect(ir(k)) + v(k)*solution(jc(k))
      end do
      residual = maxval(abs(defect))/maxval(abs(b))
    else
      call moments(nz, ir, jc, v, b, solution)
    end if
    if (.not. ieee_is_finite(residual) .or. residual > merge(1.e-6,1.e-8,order==0)) error stop 'Kinetic residual too large'
  end subroutine

  subroutine moments(nz, ir, jc, v, b, g)
    integer, intent(in) :: nz, ir(:), jc(:)
    real, intent(in) :: v(:), b(:)
    real, intent(out) :: g(:)
    integer :: i, j, k, l, u, t, r, c, h, ld, ne(0:17), n(0:17), offset(size(b))
    integer :: width, height, info
    integer, allocatable :: piv(:)
    real :: angle, scale
    real, allocatable :: phi(:,:), test(:,:), block(:,:,:,:), y(:,:), transfer(:,:,:), joint(:,:), x(:)
    real :: defect(size(b))
    h = 2*order+1
    ne(0:3) = low
    ne(4:17) = high
    n = 3*ne*h
    ld = maxval(n)
    allocate(phi(h,33), test(h,size(b)), block(ld,ld,-1:1,0:17), y(ld,0:17))
    allocate(transfer(ld,ld+1,2:17), joint(2*ld,2*ld), x(2*ld), piv(2*ld))
    do t=1,33
      angle = 2*pi*(t-1)/33
      phi(1,t) = 1/sqrt(33.)
      do u=1,order
        phi(2*u,t) = sqrt(2./33)*cos(u*angle)
        phi(2*u+1,t) = sqrt(2./33)*sin(u*angle)
      end do
    end do
    ! The l=0 density and energy constraints replace the first poloidal row.
    offset = -1
    y = 0
    do i=1,size(b)
      l = ix_indx(i)
      if (ie_indx(i) >= ne(l)) cycle
      t = it_indx(i)
      r = ((is_indx(i)-1)*ne(l)+ie_indx(i))*h
      offset(i) = r
      test(:,i) = phi(:,t)
      if (l==0 .and. ie_indx(i)<2) then
        test(:,i) = test(:,i)-phi(:,1)
        if (t==1) test(1,i) = 1
      end if
      y(r+1:r+h,l) = y(r+1:r+h,l)+test(:,i)*b(i)
    end do
    scale = maxval(abs(y))
    ! Project each native entry into the three block bands. Above the
    ! interspecies cutoff only the cross-species field term is removed.
    block = 0
    do k=1,nz
      i = ir(k)
      j = jc(k)
      r = offset(i)
      c = offset(j)
      l = ix_indx(i)
      if (r<0 .or. c<0 .or. v(k)==0) cycle
      if (l>order .and. is_indx(i)/=is_indx(j)) cycle
      t = ix_indx(j)-l
      if (abs(t)>1) error stop 'Unexpected Legendre coupling'
      do u=1,h
        block(r+1:r+h,c+u,t,l) = block(r+1:r+h,c+u,t,l)+test(:,i)*(v(k)*phi(u,it_indx(j)))
      end do
    end do
    ! Propagate both the lower block and the source, including the l=3 drive.
    do l=17,2,-1
      height = n(l)
      width = n(l-1)
      transfer(:height,:width,l) = block(:height,:width,-1,l)
      transfer(:height,width+1,l) = y(:height,l)
      call dgesv(height,width+1,block(1,1,0,l),ld,piv,transfer(1,1,l),ld,info)
      if (info/=0) error stop 'Schur pivot failure'
      call dgemm('N','N',width,width,height,-1.,block(1,1,1,l-1),ld,transfer(1,1,l),ld,1.,block(1,1,0,l-1),ld)
      y(:width,l-1) = y(:width,l-1)-matmul(block(:width,:height,1,l-1),transfer(:height,width+1,l))
    end do
    r = n(0)
    joint(:r,:r) = block(:r,:r,0,0)
    joint(:r,r+1:2*r) = block(:r,:r,1,0)
    joint(r+1:2*r,:r) = block(:r,:r,-1,1)
    joint(r+1:2*r,r+1:2*r) = block(:r,:r,0,1)
    x(:r) = y(:r,0)
    x(r+1:2*r) = y(:r,1)
    call dgesv(2*r,1,joint,2*ld,piv,x,2*ld,info)
    if (info/=0) error stop 'Constrained solve failed'
    y(:r,0) = x(:r)
    y(:r,1) = x(r+1:2*r)
    do l=2,17
      height = n(l)
      width = n(l-1)
      y(:height,l) = transfer(:height,width+1,l)-matmul(transfer(:height,:width,l),y(:width,l-1))
    end do
    ! Lift the solution for NEO transport and check the projected residual
    ! directly against the retained entries of the original sparse matrix.
    g = 0
    do i=1,size(b)
      r = offset(i)
      if (r>=0) g(i) = dot_product(phi(:,it_indx(i)),y(r+1:r+h,ix_indx(i)))
    end do
    defect = -b
    do k=1,nz
      i = ir(k)
      j = jc(k)
      if (ix_indx(i)>order .and. is_indx(i)/=is_indx(j)) cycle
      defect(i) = defect(i)+v(k)*g(j)
    end do
    y = 0
    do i=1,size(b)
      r = offset(i)
      l = ix_indx(i)
      if (r>=0) y(r+1:r+h,l) = y(r+1:r+h,l)+test(:,i)*defect(i)
    end do
    residual = maxval(abs(y))/scale
  end subroutine
end module

program rotating_discharge
  use neo_interface
  use neo_globals, only: n_omp, NEO_COMM_WORLD
  use expro, only: expro_shot, expro_time, expro_n_ion, expro_name, expro_error
  use reg19_projection
  use iso_fortran_env, only: error_unit
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer :: i, a, j, field
  integer, parameter :: orders(4) = [0,3,5,7], lo(4) = [7,4,7,4], hi(4) = [7,4,4,7]
  real :: result(3)
  call neo_init_serial('./')
  ! The serial expro reader uses communicator zero.
  NEO_COMM_WORLD = 0
  n_omp = 1
  neo_collision_model_in = 4
  neo_sim_model_in = 2
  neo_silent_flag_in = 1
  neo_profile_model_in = 2
  neo_profile_erad0_model_in = 1
  neo_rotation_model_in = 2
  neo_n_species_in = 3
  neo_n_radial_in = 1
  neo_n_energy_in = 6
  neo_n_xi_in = 17
  neo_n_theta_in = 33
  neo_ae_flag_in = 0
  print '(a)', 'r,order,low,high,field,Pi_D,Pi_C,J,residual'
  ! Read the upstream reg19 profile at the five deck radii, one surface per call.
  do i=1,5
    neo_rmin_over_a_in = 0.1+(0.5-0.1)*(i-1.)/4
    do a=1,4
      order = orders(a)
      do j=1,merge(1,4,order==0)
        low = lo(j)
        high = hi(j)
        do field=-1,1
          if (j>1 .and. field/=0) cycle
          neo_epar0_in = field*1.e-7
          residual = -1.
          call neo_run()
          if (neo_error_status_out/=0) error stop neo_error_message_out
          if (expro_error/=0 .or. expro_shot/=141459 .or. expro_time/=3890) error stop 'Expected DIII-D 141459 at 3890 ms'
          if (expro_n_ion/=2 .or. any(expro_name(:2)/=['D','C'])) error stop 'Expected D and C'
          if (residual<0) error stop 'Rotation solve was not selected'
          result(:2) = neo_mflux_dke_out(:2) + neo_mflux_gv_out(:2)
          result(3) = neo_jpar_dke_out
          if (.not. all(ieee_is_finite(result))) error stop 'Invalid transport'
          print '(f4.1,",",3(i0,","),*(es25.16e3,:,","))', neo_rmin_over_a_in,order,low,high,neo_epar0_in,result,residual
        end do
      end do
    end do
    flush(6)
    write(error_unit,'(a,i1)') 'Completed DIII-D surface ',i
  end do
end program
