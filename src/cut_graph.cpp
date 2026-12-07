/**
 * \file cut_graph.cpp
 * Contains all the core functions needed to exectute the Linear Program and return the cuts. 
 */

#include <cassert>
#include <cut_graph.h>
#include <iostream>
#include<highs/Highs.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <mpi.h>
#include <types.h>

/** 
 * Local stucture used to communicate results of computations between ranks while performing the lagrangian relaxation algorithm.
 */
struct Lambda_reult{
    double lambda;
    double g;
};


/**
 * Solves the Linear Program classically, meaning on a single node with no parallelism, and prints the result. Mainly used for testing.
 * @param p number of levels
 * @param k number of cuts
 * @param d minimum distance between cuts
 * @param l list of level sizes
 */
void linprog_solver_classic(int p, int k, int d, vector<double> l){
    HighsModel model;
    int num_col = p, num_row = p - d +2;
    
    //constraint matrix 
    vector<int> start(num_row + 1);   
    start[0] = 0;
    start[1] = p;  
    for (int i = 1; i < num_row; ++i) {
        start[i + 1] = start[i] + d;
    }
    
    int nz = start[num_row], pos = 0;

    vector<int> idx(nz);
    for (int j = 0; j < num_col; ++j) {
        idx[pos++] = j;
    }

    // Rows 1..num_row-1
    for (int r = 1; r < num_row; ++r) {
        for (int j = r - 1; j < r - 1 + d; ++j) {
            if (j < num_col) {
                idx[pos++] = j;
            }
        }
    }
    vector<double> val(nz,1.0);
    vector<double> col_lower(num_col), col_upper(num_col), row_lower(num_row), row_upper(num_row), level_sizes(l);
    //Lower and Upper bounds of variables
    std::fill_n(col_upper.begin(),num_col,1.0);
    std::fill_n(col_lower.begin(),num_col,0.0);

    //LHS and RHS of constraints
    std::fill_n(row_upper.begin(),num_row,1.0);
    row_upper.at(0) = k;
    std::fill_n(row_lower.begin(),num_row,0.0);
    row_lower.at(0) = k; 


    model.lp_.num_row_ = num_row;
    model.lp_.num_col_ = num_col;
    model.lp_.sense_ = ObjSense::kMinimize;
    model.lp_.a_matrix_.format_ = MatrixFormat::kRowwise;
    model.lp_.a_matrix_.start_ = start;
    model.lp_.a_matrix_.index_ = idx;
    model.lp_.a_matrix_.value_ = val;
    model.lp_.offset_ = 0;
    model.lp_.col_cost_ = level_sizes;
    model.lp_.col_lower_ = col_lower;
    model.lp_.col_upper_ = col_upper;
    model.lp_.row_lower_ = row_lower;
    model.lp_.row_upper_ = row_upper;

    // Create a Highs instance
    Highs highs;
    HighsStatus return_status;
    highs.setOptionValue("output_flag", false);
    //highs.setOptionValue("solver","hipo");
    //highs.setOptionValue("parallel","on");
    
    return_status = highs.passModel(model);
    if (return_status == HighsStatus::kError) {
        std::cerr << "Passing model to HiGHS failed." << std::endl;
        std::cerr << highsStatusToString(return_status) << std::endl;
        exit(1);
    }

    const HighsLp &lp = highs.getLp();

    return_status = highs.run();
    if (return_status == HighsStatus::kError) {
        std::cerr << "Running model with HiGHS failed." << std::endl;
        std::cerr << highsStatusToString(return_status) << std::endl;
        exit(1);
    }

    const HighsModelStatus &model_status = highs.getModelStatus();
    if (model_status != HighsModelStatus::kOptimal) {
        std::cerr << "HiGHS model status is not kOptimal." << std::endl;
        std::cerr << highs.modelStatusToString(model_status) << std::endl;
        if (highs.getModelStatus() != HighsModelStatus::kUnknown) {
            exit(1);
        }
    }

    const HighsInfo &info = highs.getInfo();
    std::cout << "Simplex iteration count: " << info.simplex_iteration_count << std::endl;
    std::cout << "Objective function value: " << info.objective_function_value << std::endl;
    std::cout << "Primal  solution status: " << highs.solutionStatusToString(info.primal_solution_status) << std::endl;
    std::cout << "Dual    solution status: " << highs.solutionStatusToString(info.dual_solution_status) << std::endl;
    std::cout << "Basis: " << highs.basisValidityToString(info.basis_validity) << std::endl;

    const HighsSolution &solution = highs.getSolution();
    int cost = 0;
    for (int i = 0; i < model.lp_.num_col_; ++i){
        std::cout << "x[" << i << "] = " << solution.col_value[i] << "\n"; 
        cost += solution.col_value[i]*l[i];
    }
    std::cout<<cost;


} 


/**
 * Builds a Highs Model for a specified number of levels, minimum distance, and level sizes.
 * @param p number of levels
 * @param d minimum distance between cuts
 * @param base_cost list of level sizes
 * @return Highs model ready to solve. 
 */
HighsModel build_lp_model(int p, int d, const vector<double>& base_cost) {
    HighsModel model;

    const int num_col = p;
    const int num_row = p - d + 1;

    // Constraint matrix (row-wise)
    vector<int> start(num_row + 1, 0);
    vector<int> index;
    vector<double> value;

    for (int r = 0; r < num_row; ++r) {
        int row_nz = 0;
        for (int j = r; j < r + d && j < num_col; ++j) {
            index.push_back(j);
            value.push_back(1.0);
            ++row_nz;
        }
        start[r + 1] = start[r] + row_nz;
    }

    model.lp_.num_col_ = num_col;
    model.lp_.num_row_ = num_row;
    model.lp_.sense_   = ObjSense::kMinimize;
    model.lp_.offset_  = 0.0;

    model.lp_.a_matrix_.format_ = MatrixFormat::kRowwise;
    model.lp_.a_matrix_.start_  = start;
    model.lp_.a_matrix_.index_  = index;
    model.lp_.a_matrix_.value_  = value;

    model.lp_.col_lower_.assign(num_col, 0.0);
    model.lp_.col_upper_.assign(num_col, 1.0);

    model.lp_.row_lower_.assign(num_row, 0.0);
    model.lp_.row_upper_.assign(num_row, 1.0);

    model.lp_.col_cost_ = base_cost;

    return model;
}


/**
 * Shifts level sizes vector by a specified lambda
 * @param base_cost vector of sizes
 * @param lambda shift to implement
 * @return new vector of shifted sizes
 */
vector<double> shifted_cost(const vector<double>& base_cost, double lambda) {
    vector<double> cost(base_cost);
    std::transform(cost.begin(), cost.end(), cost.begin(),
                   [lambda](double c) { return c + lambda; });
    return cost;
}

/**
 * Perturbates the sizes by a deterministic epsilon. This is done to ensure a high probability of success of the lagrangian relaxation algorithm, since some problems arise with the way Highs chooses solutions when there are multiple equivalent ones.
 * In order to affoard larger perturbations, the sizes are also multiplied by 10. This does not affect the solution. 
 * @param costs vector of sizes
 * @return new vector of perturbed sizes
 */vector<double>  process_costs(const vector<label_t>&costs){
    vector<double> processed_costs(costs.size());
    for(int i = 0; i < costs.size(); i++ ){
        processed_costs[i] = 10.0*costs[i];
        processed_costs[i] = ((double) i) /costs.size() + costs[i];
    }
    return processed_costs;
}

/**
 * computes g function of a given solution. In this implementation there is only the equality constraint to evalue, meaning it is a scalar function.
 * @param solution a solution of the LP
 * @param k number of cuts
 * @return sum of the entries of the solution minus k
 */
double g(HighsSolution solution, int k){
    double g = 0.0;
    for (int i = 0; i < solution.col_value.size(); ++i) {
        g += solution.col_value[i];
    }
    return g - k;
}

/**
 * Solves a LP and returns the corresponding evaluation of g
 * @param highs instance of Highs
 * @param model model of LP to solve
 * @param cost vector of level sizes
 * @param k number of cuts
 * @return g of the solution of the LP
 */
double solve_and_compute_g(
    Highs& highs,
    HighsModel& model,
    const vector<double>& cost,
    int k
) {
    model.lp_.col_cost_ = cost;

    HighsStatus status = highs.passModel(model);
    if (status == HighsStatus::kError) {
        std::cerr << "Passing model to HiGHS failed." << std::endl;
        std::cerr << highsStatusToString(status) << std::endl;
        exit(1);
    }

    status = highs.run();
    if (status == HighsStatus::kError) {
        std::cerr << "Running model with HiGHS failed." << std::endl;
        std::cerr << highsStatusToString(status) << std::endl;
        exit(1);
    }
    if (highs.getModelStatus() != HighsModelStatus::kOptimal) {
        std::cerr << "HiGHS model status in not kOptimal." << std::endl;
        std::cerr << highs.modelStatusToString(highs.getModelStatus()) << std::endl;
        if (highs.getModelStatus() != HighsModelStatus::kUnknown) {
            exit(1);
        }
    }


    double cg = g(highs.getSolution(), k);
    return cg;

}


/**
 * Finds upper and lower bounds of lambda in order to start the n-ary search of the root of g. This is done by starting with lambda = -1 and multiplying it by a factor until g crosses 0. then the last and second to last lambdas are returned as lower and upper bounds.
 * This method is very solid and it always provides the correct bounds for a scalar (continuous monotonic) g. However it is currently not used since a simpler and faster method is enough for our specific context: simply using the minimum and maximum level sizes as bounds is correct and computationally cheaper than this method.
 * @param highs instance of Highs
 * @param model the model of the LP 
 * @param base_cost sizes of levels
 * @param k number of cuts
 * @param lambda_L where the lower bound will be returned
 * @param lambda_U where the upper bound will be returned
 * @param g_L where g(lambda_L) will be returned
 * @param g_U where g(lambda_U) will be returned
 */
void bracket_lambda(
    Highs& highs,
    HighsModel& model,
    const vector<double>& base_cost,
    int k,
    double& lambda_L,
    double& lambda_U,
    double& g_L,
    double& g_U
) {
    lambda_L = -1.0;
    lambda_U = 0.0;

    int iter = 0;
    g_L = solve_and_compute_g(
        highs, model, shifted_cost(base_cost, lambda_L), k
    );

    while (g_L < 0.0 && iter < 20) {
        lambda_U = lambda_L;
        g_U = g_L;
        lambda_L *= 4;
        g_L = solve_and_compute_g(
            highs, model, shifted_cost(base_cost, lambda_L), k
        );

        ++iter;
    }
}



/**
 * performs parallel n-ary search for the root of g. 
 * Until the root is found (or the threshold number of cycles is reached), every node computes the solution of relaxed problem with a different lambda within the upper and lower bounds, and returns the corresponding g evaluation. A master node then computes and coordinates the synchronisation of the new bounds. 
 * @param comm global MPI communicator
 * @param highs instance of Highs
 * @param model the model of the LP 
 * @param base_cost sizes of levels
 * @param k number of cuts
 * @param lambda_L where the lower bound will be returned
 * @param lambda_U where the upper bound will be returned
 * @param g_L where g(lambda_L) will be returned
 * @param g_U where g(lambda_U) will be returned
 * @return the root of g. If the threshold number of cycles is reached, it returns the lambda corresponding to the evaluation of g closest to 0 computed to that point, multiplied by -1. 
 */
double find_lambda_parallel(
    MPI_Comm comm,
    Highs& highs,
    HighsModel& model,
    const vector<double>& base_cost,
    int k,
    double lambda_L,
    double lambda_U,
    double g_L,
    double g_U
) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);
    double lambda;
    double g_val;
    double global_min_g_lambda = 0.0;
    double global_min_g = 0.0;
    int found_lambda = 0;
    double old_lambda_L = lambda_L, old_lambda_U = lambda_U;
    for (int iter = 0; iter < 50 && !found_lambda; ++iter) {
        if(found_lambda)
            break;
        Lambda_reult r;
        r.lambda = (lambda_U + (rank +1)*(lambda_L - lambda_U)/(nprocs+1));
        r.g = solve_and_compute_g(highs, model, shifted_cost(base_cost, r.lambda), k);


        if(rank >0){
            MPI_Send(&r,sizeof(Lambda_reult),MPI_BYTE,0,0,comm);
        }
        else{
            MPI_Status status;
            Lambda_reult buffer;

            if(r.g >= g_L && r.g <= 0){
                g_L = r.g;
                old_lambda_U = lambda_U;
                lambda_U = r.lambda;
            } else if( r.g <= g_U && r.g >= 0){
                g_U = r.g;
                old_lambda_L = lambda_L;
                lambda_L = r.lambda;
            }
            if(nprocs > 1){
                for(int i = 0; i<nprocs-1; i++){
                    MPI_Recv(&buffer,sizeof(Lambda_reult),MPI_BYTE,MPI_ANY_SOURCE,MPI_ANY_TAG,comm,&status);
                    if (buffer.g >= g_L && buffer.g <= 0){
                        g_L = buffer.g;
                        old_lambda_U = lambda_U;
                        lambda_U = buffer.lambda;
                    } else if ( buffer.g <= g_U && buffer.g >= 0 ){
                        g_U = buffer.g;
                        old_lambda_L = lambda_L;
                        lambda_L = buffer.lambda;
                    }
                }
            }



            if(g_L > -1e-4){
                global_min_g = g_L;
                global_min_g_lambda = lambda_U;
                found_lambda = 1;
            } else if (g_U < 1e-4){

                global_min_g = g_U;
                global_min_g_lambda = lambda_L;
                found_lambda = 1;
            }



        }

            MPI_Bcast(&found_lambda,1,MPI_INT,0,comm);
            MPI_Bcast(&lambda_L,1,MPI_DOUBLE,0,comm);
            MPI_Bcast(&lambda_U,1,MPI_DOUBLE,0,comm);
            MPI_Barrier(comm);

            if(found_lambda){
                break;
            }

            if(lambda_U == old_lambda_U && lambda_L == old_lambda_L){
                return -1*lambda_U;
            }


    }
    return  global_min_g_lambda;
}

/**
 * Solves the LP using lagrangian relaxation, meaning the equality constraint is moved into the objective function using a lagrangian multiplier lambda, then the lambda that corresponds to a solution with the correct number of cuts is searched with parallel n-ary search, then the chosen levels are reconstructed from the solution and returned.
 * There is a (small, but existent) chance that the search does converge before the limit of cycles is reached, in this case the returned solution is reconstructed from the closest optimal lambda. That solution is correct, meaning the number of cuts and minimum distance are respected, but there is the possiblity that the total cost is not actually minimal, but still close to it. 
 * @param comm global MPI communicator
 * @param p number of levels
 * @param k number of cuts
 * @param d minimum distance between cuts
 * @return chosen levels to cut
 */
std::vector<label_t> linprog_solver_lagrangian(
    MPI_Comm comm,
    int p,
    int k,
    int d,
    const vector<label_t>& level_sizes

) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);
    double buff[4];
    double lambda_L, lambda_U, g_L, g_U;
    Highs highs;
    highs.setOptionValue("parallel","on");
    highs.setOptionValue("solver","pdlp");
    highs.setOptionValue("output_flag", false);
    HighsModel model;
    vector<double> processed_sizes(p);
    vector<label_t> chosen_levels;

    if(rank == 0){
        processed_sizes = process_costs(level_sizes);
        model = build_lp_model(p, d, processed_sizes);
        //bracket_lambda(highs, model, processed_sizes, k, lambda_L, lambda_U, g_L, g_U);
        auto minmax = minmax_element(processed_sizes.begin(), processed_sizes.end());

        lambda_U = -1*(double) *minmax.first;
        lambda_L = -1*(double) *minmax.second;
        g_U = solve_and_compute_g(highs, model, shifted_cost(processed_sizes, lambda_L), k);
        g_L = solve_and_compute_g(highs, model, shifted_cost(processed_sizes, lambda_U), k);


        buff[0] = lambda_L;
        buff[1] = lambda_U;
        buff[2] = g_L;
    }
    MPI_Bcast(
        buff,
        3,
        MPI_DOUBLE,
        0,
        comm
    );
    MPI_Bcast(
        processed_sizes.data(),
        p,
        MPI_DOUBLE,
        0,
        comm
    );
    if(rank > 0){
        model = build_lp_model(p, d, processed_sizes);
    }


    lambda_L = buff[0];
    lambda_U = buff[1];
    g_L = buff[2];
    double lambda = find_lambda_parallel(comm, highs, model, processed_sizes, k, lambda_L, lambda_U, g_L, g_U);


    if(rank == 0){
        if(lambda > 0){
            std::cout<< "possible suboptimal solution" << std::endl;
            lambda *= -1.0;
        }
        double g = solve_and_compute_g(highs, model, shifted_cost(processed_sizes,lambda), k);
    const HighsSolution& sol = highs.getSolution();
        int level_count = 0;
        for (int i = 0; i < model.lp_.num_col_; ++i){
            if(sol.col_value[i] == 1 ){
                level_count ++;
                chosen_levels.push_back(i);
            }
            if(level_count >= k )
                break;
        }
    }
    return chosen_levels;
}

