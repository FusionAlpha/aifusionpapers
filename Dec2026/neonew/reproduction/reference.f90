! Reference and analytic curves. The clock covers the unchanged local NEO call.
program reference
  use iso_fortran_env, only: int64, error_unit
  use cases
  implicit none
  integer :: g, p, i, k
  integer(int64) :: start, finish, rate
  real :: y(8, 9), ms
  call read_cases()
  call system_clock(count_rate=rate)
  print '(a)', 'group,profile,radius_id,r,particle,energy,current,hs_particle,hs_energy,redl,hh_particle,hh_energy,ms'
  do g = 1, 3
    k = ion(g)
    do p = 0, 8
      call system_clock(start)
      do i = 1, 9
        call set_surface(g, max(1, p), i)
        call neo_run()
        if (neo_error_status_out /= 0) error stop neo_error_message_out
        y(:, i) = [neo_pflux_dke_out(k) + neo_pflux_gv_out(k), neo_efluxncv_dke_out(k) + neo_efluxncv_gv_out(k), &
                   neo_jpar_dke_out, neo_pflux_thHS_out(k), neo_eflux_thHS_out(k), neo_jpar_thSmod_out, &
                   neo_pflux_thHH_out, neo_eflux_thHHi_out]
      end do
      call system_clock(finish)
      if (p == 0) cycle
      ms = 1000.0*(finish - start)/rate
      do i = 1, 9
        print '(3(i0,","),*(es25.16e3,:,","))', g, p, i, points(1, i, p, g), y(:, i), ms
      end do
      flush (6)
      write (error_unit, '(a,2i3,f12.2)') 'NEO group, profile and ms ', g, p, ms
    end do
  end do
end program
