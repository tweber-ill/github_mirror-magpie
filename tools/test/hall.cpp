/**
 * magdyn -- topology test
 * @author Tobias Weber <tweber@ill.fr>
 * @date 2-jan-2027
 * @license GPLv3, see 'LICENSE' file
 *
 * ----------------------------------------------------------------------------
 * Magpie
 * Copyright (C) 2022-2027  Tobias WEBER (Institut Laue-Langevin (ILL),
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3 of the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 * ----------------------------------------------------------------------------
 */

// clang++ -std=c++20 -O2 -I../.. -I/opt/homebrew/include -o hall hall.cpp -L/opt/homebrew/lib/gcc/current -llapacke -llapack -lblas -lgfortran

#include <iostream>
#include <iomanip>

#include "libs/magdyn.h"


// types
using t_real = double;
using t_cplx = std::complex<t_real>;
using t_mat = tl2::mat<t_cplx>;
using t_vec = tl2::vec<t_cplx>;
using t_size = std::size_t;

using t_magdyn = magdyn::MagDyn<
	t_mat, t_vec,
	t_cplx, t_real,
	t_size>;

using t_vec3_real = typename t_magdyn::t_vec3_real;
using t_mat33_real = typename t_magdyn::t_mat33_real;
using SofQE = typename t_magdyn::SofQE;

// constants
static constexpr t_real eps = 1e-6;


int main(int argc, const char **argv)
{
	if(argc <= 1)
	{
		std::cerr << "Please give a magdyn file." << std::endl;
		return -1;
	}

	// magnon calculator
	t_magdyn magdyn{};
	bool ok = magdyn.Load(argv[1]);
	if(!ok)
		return -1;

	magdyn.SetEpsilon(eps);
	magdyn.SetPerformChecks(false);
	magdyn.SetSilent(false);
	magdyn.SetUniteDegenerateEnergies(false);

	t_vec3_real Q_start = tl2::create<t_vec3_real>({ 0., 0., 0. });
	t_vec3_real Q_dir1 = tl2::create<t_vec3_real>({ 1., 0., 0. });
	t_vec3_real Q_dir2 = tl2::create<t_vec3_real>({ 0., 1., 0. });
	t_vec3_real Q_dir3 = tl2::create<t_vec3_real>({ 0., 0., 1. });

	t_size grid_size = 64;
	t_size num_threads = 8;
	int calc_method = 2;
	std::vector<t_real> Ts = tl2::linspace<t_real>(1., 25., 64);
	std::vector<t_vec3_real> ks = magdyn.CalcThermalHallConductivity3d(
	  Q_start, Q_dir1, Q_dir2, Q_dir3, grid_size, grid_size, grid_size, Ts,
	  num_threads, calc_method);

	int w = 15;
	std::cout << "# thermal hall conductivities in units of W / (K * m)\n";
	std::cout << std::setw(w) << std::left << "# T (K)"
		<< std::setw(w) << std::left << "k_yz"
		<< std::setw(w) << std::left << "k_zx"
		<< std::setw(w) << std::left << "k_xy"
		<< std::endl;

	for(t_size idx = 0; idx < ks.size(); ++idx)
	{
		std::cout
			<< std::setw(w) << std::left << Ts[idx]
			<< std::setw(w) << std::left << ks[idx][0]
			<< std::setw(w) << std::left << ks[idx][1]
			<< std::setw(w) << std::left << ks[idx][2]
			<< std::endl;
	}

	return 0;
}
