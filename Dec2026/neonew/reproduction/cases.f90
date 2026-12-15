! The rows are in local NEO units. The three groups and their species order are fixed.
module cases
  use neo_interface
  use neo_globals, only: n_omp
  implicit none
  integer, parameter :: ion(3) = [1, 3, 3]
  real :: points(29, 9, 8, 3)
contains
  subroutine read_cases()
    integer :: g, p, i, a, b, c
    read (*, *)
    do g = 1, 3
      do p = 1, 8
        do i = 1, 9
          read (*, *) a, b, c, points(:, i, p, g)
          if (any([a, b, c] /= [g, p, i])) error stop 'Unexpected profile order'
        end do
      end do
    end do
    call neo_init_serial('./')
    n_omp = 1
    neo_n_energy_in = 6
    neo_n_xi_in = 17
    neo_n_theta_in = 33
    neo_ae_flag_in = 0
    neo_profile_model_in = 1
    neo_collision_model_in = 4
    neo_rotation_model_in = 1
    neo_sim_model_in = 2
    neo_silent_flag_in = 1
  end subroutine

  subroutine set_surface(g, p, i)
    integer, intent(in) :: g, p, i
    neo_n_species_in = merge(2, 3, g == 1)
    neo_equilibrium_model_in = merge(2, 0, g == 3)
    neo_btccw_in = merge(1, -1, g == 3)
    neo_ipccw_in = neo_btccw_in
    associate (x => points(:, i, p, g))
      neo_rmin_over_a_in = x(1)
      neo_rmaj_over_a_in = x(2)
      neo_rho_star_in = x(3)
      neo_q_in = x(4)
      neo_nu_1_in = x(5)
      neo_shear_in = x(6)
      neo_dphi0dr_in = x(7)
      neo_zmag_over_a_in = x(8)
      neo_kappa_in = x(9)
      neo_delta_in = x(10)
      neo_shape_cos1_in = x(11)
      neo_z_in(1:3) = x(12:14)
      neo_mass_in(1:3) = x(15:17)
      neo_dens_in(1:3) = x(18:20)
      neo_temp_in(1:3) = x(21:23)
      neo_dlnndr_in(1:3) = x(24:26)
      neo_dlntdr_in(1:3) = x(27:29)
    end associate
  end subroutine
end module
