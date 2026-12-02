#include "../native/rollouts.h"

// Single-world offline instrumentation. Production rollout workers never install this callback.
struct LoadTrace {
    mjData* data;
    int ids[2], count = 0;
    double local[6]{};
    double world[4][2][3]{}, point[4][2][3]{};
};

static thread_local LoadTrace* active_load = nullptr;

static void record_load(const mjModel*, mjData* d) {
    auto* p = active_load;
    if (!p || p->data != d || p->count >= 4) return;
    for (int i = 0; i < 2; ++i) {
        int b = p->ids[i];
        double* f = p->world[p->count][i];
        mju_mulMatVec3(f, d->xmat + 9*b, p->local + 3*i);
        std::copy_n(f, 3, d->xfrc_applied + 6*b);
        std::copy_n(d->xipos + 3*b, 3, p->point[p->count][i]);
    }
    ++p->count;
}

static void bind_cse(py::module_& m) {
    m.def("branch_histories", [](unifp::Rollouts& pool, const unifp::Snapshot& state,
                                 py::array_t<float, py::array::c_style> commands) {
        if (commands.ndim()!=2 || commands.shape(1)!=12 || commands.shape(0)<1)
            throw std::invalid_argument("expected a fixed schedule of issued policy commands");
        const int n = static_cast<int>(commands.shape(0));
        py::array_t<float> h({n,32,79});
        float* dst = h.mutable_data();
        unifp::RolloutStatus status;
        pool.evaluate(state,commands.data(),1,n,12,&status,false,
                      [&](std::size_t row,const unifp::World& w,const unifp::Command&) {
                          auto state_after = w.snapshot();
                          std::copy(state_after.history.begin(),state_after.history.end(),dst + row*2528);
                      });
        if (status.steps != static_cast<std::size_t>(n)) throw std::runtime_error(status.failure);
        return h;
    });
    m.def("history", [](const unifp::World& w) {
        py::array_t<float> out({32,79});
        auto state = w.snapshot();
        std::copy(state.history.begin(), state.history.end(), out.mutable_data());
        return out;
    });
    m.def("loaded_tick", [](py::object obj, py::array_t<float> command,
                            py::array_t<double, py::array::c_style> raw) {
        auto& w = obj.cast<unifp::World&>();
        auto* d = w.plant.data.get();
        if (mjcb_control || raw.size() != 6 || command.ndim()!=2 || command.shape(0)!=1)
            throw std::invalid_argument("requires one policy tick, six loads and no control callback");
        LoadTrace p{d, {w.finger, mj_name2id(w.plant.model.get(), mjOBJ_BODY, "body")}};
        const auto* q = d->qpos + w.plant.model->jnt_qposadr[mj_name2id(w.plant.model.get(), mjOBJ_JOINT, "base")] + 3;
        double yaw = std::atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]));
        for (int i=0; i<6; i+=3) {
            auto f = raw.data()+i;
            p.local[i] = std::cos(yaw)*f[0]-std::sin(yaw)*f[1];
            p.local[i+1] = std::sin(yaw)*f[0]+std::cos(yaw)*f[1];
            p.local[i+2] = f[2];
        }
        struct Guard {
            ~Guard() { mjcb_control = nullptr; active_load = nullptr; }
        } guard;
        active_load = &p;
        mjcb_control = record_load;
        py::dict out = obj.attr("run")(command);
        if (p.count != 4) throw std::runtime_error("unexpected physics callback count");
        py::array_t<double> f({4,2,3}), x({4,2,3});
        std::memcpy(f.mutable_data(), p.world, sizeof(p.world));
        std::memcpy(x.mutable_data(), p.point, sizeof(p.point));
        return py::make_tuple(out, f, x);
    });
}
