Each example is a single Jupyter notebook.


.. toctree::
   :caption: Examples (Notebooks)
   :maxdepth: 2
   :hidden:

   example_notebooks/deep_ritz/div_a_grad_u_2d.ipynb
   example_notebooks/deep_ritz/laplacian_2d_disk.ipynb
   example_notebooks/pinns/viscous_burger.ipynb
   example_notebooks/pinns/inhomogeneous_helmholtz.ipynb
   example_notebooks/pinns/linearized_euler.ipynb
   example_notebooks/pinns/grad_div_system.ipynb
   example_notebooks/pinns/navier_stokes_2d_square.ipynb
   example_notebooks/flows/pendulum_flow.ipynb
   example_notebooks/time_discrete/kinetic_vlasov_1d_1v.ipynb
   example_notebooks/time_discrete/rotating_transport.ipynb
   example_notebooks/time_discrete/heat_2d_implicit.ipynb
   example_notebooks/time_discrete/transport_3d_cylinder.ipynb
   example_notebooks/time_discrete/level_set_3d.ipynb
   example_notebooks/geometry/bean_2d_sdf

.. grid:: 2
   :gutter: 3

   .. grid-item-card:: 1D viscous Burger equation
      :link: example_notebooks/pinns/viscous_burger
      :link-type: doc
      :img-top: _static/images/example_notebooks/viscous_burger.png
      :img-alt: viscous Euler example

      Solves the viscous Burgers advection equation in 1D using a PINN.

   .. grid-item-card:: Inhomogeneous Helmholtz equation
      :link: example_notebooks/pinns/inhomogeneous_helmholtz
      :link-type: doc
      :img-top: _static/images/example_notebooks/inhomogeneous_helmholtz.png
      :img-alt: inhomogeneous Helmholtz example

      Solves an inhomogeneous Helmholtz equation using a PINN and
      a MLP with multi-scale Fourier features.

   .. grid-item-card:: Linearized Euler system
      :link: example_notebooks/pinns/linearized_euler
      :link-type: doc
      :img-top: _static/images/example_notebooks/linearized_euler.png
      :img-alt: linearized Euler example

      Solves the linearized Euler system using a PINN.

   .. grid-item-card:: Grad div system 2D
      :link: example_notebooks/pinns/grad_div_system
      :link-type: doc
      :img-top: _static/images/example_notebooks/grad_div_system.png
      :img-alt: grad div example

      Solves a 2D grad div system with PINNs.

   .. grid-item-card:: Div A grad u system 2D
      :link: example_notebooks/deep_ritz/div_a_grad_u_2d
      :link-type: doc
      :img-top: _static/images/example_notebooks/div_a_grad_u_2d.png
      :img-alt: div A grad u example

      Solves a 2D div A grad u system with the deep Ritz method.

   .. grid-item-card:: Navier Stokes system of equations
      :link: example_notebooks/pinns/navier_stokes_2d_square
      :link-type: doc
      :img-top: _static/images/example_notebooks/navier_stokes_2d_square.png
      :img-alt: Navier Stokes example

      Solves a 2D Navier Stokes system with PINNs.

   .. grid-item-card:: 2D laplacian disk
      :link: example_notebooks/deep_ritz/laplacian_2d_disk
      :link-type: doc
      :img-top: _static/images/example_notebooks/laplacian_2d_disk.png
      :img-alt: 2D laplacian disk example

      Solves a 2D laplacian on a disk with the deep Ritz method.

   .. grid-item-card:: Pendulum flow
      :link: example_notebooks/flows/pendulum_flow
      :link-type: doc
      :img-top: _static/images/example_notebooks/pendulum_flow.png
      :img-alt: pendulum flow example

      Learns the flow of a pendulum ODE with different training strategies.

   .. grid-item-card:: Kinetic Vlasov equation
      :link: example_notebooks/time_discrete/kinetic_vlasov_1d_1v
      :link-type: doc
      :img-top: _static/images/example_notebooks/kinetic_vlasov_1d_1v.png
      :img-alt: kinetic Vlasov equation example

      Solves a kinetic Vlasov equation in 1D with neural Semi-Lagrangian approach.

   .. grid-item-card:: Rotating transport equation
      :link: example_notebooks/time_discrete/rotating_transport
      :link-type: doc
      :img-top: _static/images/example_notebooks/rotating_transport.png
      :img-alt: rotating transport equation example

      Solves a rotating transport equation in 2D with neural Galerkin approach.

   .. grid-item-card:: 2D heat equation
      :link: example_notebooks/time_discrete/heat_2d_implicit
      :link-type: doc
      :img-top: _static/images/example_notebooks/heat_2d_implicit.png
      :img-alt: 2D heat equation example

      Solves a 2D heat equation with discrete pinns using implicit scheme.

   .. grid-item-card:: Transport equation in a cylinder
      :link: example_notebooks/time_discrete/transport_3d_cylinder
      :link-type: doc
      :img-top: _static/images/example_notebooks/transport_3d_cylinder.png
      :img-alt: transport in cylinder example

      Solves a transport equation in a cylinder with neural Semi-Lagrangian approach.

   .. grid-item-card:: Advection of a 3D level-set function
      :link: example_notebooks/time_discrete/level_set_3d
      :link-type: doc
      :img-top: _static/images/example_notebooks/level_set_3d.png
      :img-alt: 3D level-set function example

      Solves the advection of a 3D level-set function with neural Semi-Lagrangian approach.

   .. grid-item-card:: Learning the Signed Distance Function of a shape
      :link: example_notebooks/geometry/bean_2d_sdf
      :link-type: doc
      :img-top: _static/images/example_notebooks/bean_2d_sdf.png
      :img-alt: Learning a Signed Distance Function

      Learns the Signed Distance Function of a shape given as a file of points on its contour.
